//! Protocol parameters and independent implementation choices.
mod v1;
use crate::{CodeConfig, CodeSpec, FAMILY};
use std::io::{Error, ErrorKind, Result};

/// Shape of one fold. Encode each column of a `k × fold_arity` matrix
/// independently, then commit to the `n` rows of the resulting matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoundGeometry {
    /// Symbols in each interleave before encoding.
    pub k: usize,
    /// Number of encoded positions (Merkle leaves).
    pub n: usize,
    /// Interleaves in each leaf. A fold combines these into one symbol.
    pub fold_arity: usize,
}

impl RoundGeometry {
    /// Total number of field elements before this fold, across all interleaves.
    pub fn message_len(self) -> usize {
        self.k * self.fold_arity
    }
    /// Number of Boolean variables indexing the rows of the message matrix.
    pub fn log_k(self) -> usize {
        self.k.ilog2() as usize
    }
    /// Number of low index bits eliminated in this fold (four for 16 columns).
    pub fn fold_bits(self) -> usize {
        self.fold_arity.ilog2() as usize
    }
    /// Reciprocal `n/k` of the code rate in a validated round.
    pub fn rate_denominator(self) -> usize {
        self.n / self.k
    }

    /// The low index bits select an interleave.
    pub(crate) fn split_point(self, point: &[crate::E]) -> Option<(&[crate::E], &[crate::E])> {
        (point.len() == self.log_k() + self.fold_bits()).then(|| point.split_at(self.log_k()))
    }
}

/// One encoding and its checks. The counts describe this round’s commitment,
/// even when its rows are opened after the next commitment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoundConfig {
    /// Matrix dimensions and fold arity.
    pub geometry: RoundGeometry,
    /// Row draws with replacement. Repeated indices require only one opening.
    pub queries: usize,
    /// Out-of-domain points shared by all columns. Each point gets `fold_arity` replies.
    pub ood_samples: usize,
    /// Scalar code applied independently to each column.
    pub code: CodeConfig,
    /// Base-two list-size bound in bits, retained in the v1 transcript.
    pub list_bits: usize,
    /// Agreement threshold in positions out of `n`, as recorded in the list certificate.
    pub agreement: usize,
}

/// A complete folding schedule for one multilinear evaluation.
/// Validation checks the shapes and transitions. The caller is responsible for
/// the list bounds and soundness of the chosen counts.
#[derive(Clone, Debug)]
pub struct PcsConfig {
    num_variables: usize,
    rounds: Vec<RoundConfig>,
    // Exact whitespace in the v1 plan is part of the transcript label.
    plan: String,
}

fn invalid(reason: &str) -> Error {
    Error::new(ErrorKind::InvalidInput, reason)
}

impl PcsConfig {
    /// Build a schedule for 16, 20 or 24 variables at initial rate 1/4 or 1/16.
    /// The rate halves at each switch by default. The v1 backends support
    /// 16-way folds and a 256-symbol terminal. Projected rounds may also
    /// quarter the rate and choose a different projection width at each switch.
    pub fn new(num_variables: usize, rounds: Vec<RoundConfig>) -> Result<Self> {
        Self::validated(num_variables, rounds, None)
    }

    /// Arity of the evaluation point. The original message has `2^num_variables` symbols.
    pub fn num_variables(&self) -> usize {
        self.num_variables
    }
    /// Rounds in transcript order, starting with the original commitment.
    pub fn rounds(&self) -> &[RoundConfig] {
        &self.rounds
    }

    /// Select the public weight field for all projected stages.
    /// Existing v1 schedules default to the binary subfield of degree 64.
    pub fn with_projection_bits(mut self, bits: usize) -> Result<Self> {
        for round in &mut self.rounds {
            round.code = round.code.with_projection_bits(bits)?;
        }
        Ok(self)
    }

    fn validated(
        num_variables: usize,
        rounds: Vec<RoundConfig>,
        original: Option<&str>,
    ) -> Result<Self> {
        let first = rounds.first().ok_or_else(|| invalid("empty schedule"))?;
        if !matches!(num_variables, 16 | 20 | 24)
            || first.geometry.k == 0
            || !matches!(first.geometry.rate_denominator(), 4 | 16)
        {
            return Err(invalid("unsupported message size or initial rate"));
        }
        let mut remaining = 1usize << num_variables;
        let mut previous_rate = None;
        for (index, round) in rounds.iter().enumerate() {
            // The v1 transcript binds one weight field for the whole schedule.
            if round.code.projection_bits() != first.code.projection_bits() {
                return Err(invalid("all rounds must use the same projection field"));
            }
            round
                .validate(remaining, previous_rate)
                .map_err(|err| invalid(&format!("round {}: {err}", index + 1)))?;
            remaining = round.geometry.k;
            previous_rate = Some(round.geometry.rate_denominator());
        }
        if remaining != 256 {
            return Err(invalid("the terminal must contain 256 symbols"));
        }
        let plan = original
            .map(str::to_owned)
            .unwrap_or_else(|| v1::canonical_plan(num_variables, &rounds));
        Ok(Self {
            num_variables,
            rounds,
            plan,
        })
    }
}

impl RoundConfig {
    fn validate(&self, remaining: usize, previous_rate: Option<usize>) -> Result<()> {
        let Self {
            geometry,
            queries,
            ood_samples,
            list_bits,
            agreement,
            code,
        } = *self;
        let RoundGeometry { k, n, fold_arity } = geometry;
        if fold_arity != 16 || k != remaining / fold_arity || k < 256 || !n.is_power_of_two() {
            return Err(invalid(
                "expected a 16-way fold and a power-of-two block length",
            ));
        }
        if let Some(previous) = previous_rate {
            let rate = geometry.rate_denominator();
            let quarter = code.projection_width().is_some() && rate == 4 * previous;
            if rate != 2 * previous && !quarter {
                return Err(invalid("unsupported rate transition"));
            }
        }
        if !(1..=n).contains(&ood_samples)
            || list_bits > 1000
            || !(1..=n).contains(&queries)
            || !(1..=n).contains(&agreement)
        {
            return Err(invalid(
                "invalid OOD count, list bound, query count or agreement",
            ));
        }
        self.code_spec().map(|_| ())
    }
}

impl RoundConfig {
    /// Extract the scalar code, including its projection field, without the public weights.
    pub fn code_spec(&self) -> Result<CodeSpec> {
        CodeSpec::new(self.geometry.k, self.geometry.n, self.code)
    }
    /// Decode an archived single-stage encoder plan.
    pub fn encoder_round(line: &str, widths: &[usize]) -> Result<Self> {
        let mut fields = line.split_whitespace();
        let (Some(family), Some(vars), Some(rate), Some(stage), None) = (
            fields.next(),
            fields.next(),
            fields.next(),
            fields.next(),
            fields.next(),
        ) else {
            return Err(invalid("expected one encoder stage"));
        };
        if family != FAMILY || widths.len() > 1 {
            return Err(invalid("incorrect encoder family or width count"));
        }
        let round = v1::parse_round(stage, widths.first().copied())?;
        let g = round.geometry;
        let log_rate = rate.parse::<usize>().map_err(|_| invalid("invalid rate"))?;
        if !(1..=6).contains(&log_rate)
            || g.n != 1 << 18
            || g.k != g.n >> log_rate
            || vars.parse() != Ok(g.log_k() + g.fold_bits())
        {
            return Err(invalid("inconsistent encoder grid dimensions"));
        }
        round.validate(g.message_len(), None)?;
        Ok(round)
    }
}
