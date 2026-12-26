//! Compatibility with archived TSV plans. The original bytes, including field
//! separators, determine the transcript label. The line ending is excluded.
use super::{CodeConfig, FAMILY, PcsConfig, RoundConfig, RoundGeometry, invalid};
use std::{fmt::Write, io::Result};

fn number(text: &str) -> Result<usize> {
    text.parse()
        .map_err(|_| invalid("expected a nonnegative integer"))
}

impl PcsConfig {
    /// Load a trusted schedule. V1 stores projection width in the manifest.
    pub fn from_plan(line: &str, projected_width: Option<usize>) -> Result<Self> {
        Self::from_plan_with_widths(line, projected_width.as_slice())
    }

    /// Supply one width for all rounds or one per projected round, in order.
    /// Non-projected backends take an empty slice.
    pub fn from_plan_with_widths(line: &str, widths: &[usize]) -> Result<Self> {
        let line = line.trim_end_matches(['\r', '\n']);
        let mut fields = line.split_whitespace();
        if fields.next() != Some(FAMILY) {
            return Err(invalid("wrong code family for this package"));
        }
        let num_variables = number(fields.next().unwrap_or(""))?;
        let initial = number(fields.next().unwrap_or(""))?;
        if !matches!(initial, 2 | 4) {
            return Err(invalid("unsupported initial rate"));
        }
        let mut rounds = Vec::new();
        for (i, field) in fields.enumerate() {
            let width = match widths {
                [one] => Some(*one),
                _ => widths.get(i).copied(),
            };
            let round = parse_round(field, width)?;
            if i == 0 && round.geometry.k.checked_mul(1 << initial) != Some(round.geometry.n) {
                return Err(invalid("first round does not match initial rate"));
            }
            rounds.push(round);
        }
        if widths.len() > 1 && widths.len() != rounds.len() {
            return Err(invalid("expected one width per projected round"));
        }
        Self::validated(num_variables, rounds, Some(line))
    }

    /// The v1 schedule text bound into the transcript. PRS widths are supplied separately.
    pub fn plan(&self) -> &str {
        &self.plan
    }

    pub(crate) fn label(&self, digests: &str) -> String {
        let line = &self.plan;
        let first = self.rounds[0].code;
        match first {
            CodeConfig::ReedSolomon => format!("scalar-johnson-ood:rbr:v1:{line}"),
            CodeConfig::Augmented { .. } => {
                format!("aug-rs-rbr:elliptic-unit-message:v1:{line}:{digests}")
            }
            CodeConfig::Projected { width } | CodeConfig::Projected128 { width } => {
                let bits = first.projection_bits().unwrap();
                // Constant schedules retain the original compact v1 label.
                let widths = if self.rounds.iter().all(|r| r.code == first) {
                    width.to_string()
                } else {
                    self.rounds
                        .iter()
                        .map(|r| r.code.projection_width().unwrap().to_string())
                        .collect::<Vec<_>>()
                        .join("/")
                };
                format!(
                    "projected-self:native-leaves:v1:width{widths}:stride1:k{bits}:resident:{digests}:{line}"
                )
            }
        }
    }
}

pub(super) fn parse_round(field: &str, projected_width: Option<usize>) -> Result<RoundConfig> {
    let numbers = field
        .strip_suffix(",0/0/0/0")
        .ok_or_else(|| invalid("expected zero agreement loss"))?;
    let [
        fold_bits,
        log_rate,
        k,
        n,
        checks,
        spacing,
        window,
        stride,
        list_bits,
        dimension,
        ood_samples,
        fresh,
        queries,
        agreement,
    ]: [usize; 14] = numbers
        .split(',')
        .map(number)
        .collect::<Result<Vec<_>>>()?
        .try_into()
        .map_err(|_| invalid("expected 14 stage fields"))?;

    if fold_bits != 4
        || fresh != 0
        || log_rate >= usize::BITS as usize
        || k.checked_mul(1usize << log_rate) != Some(n)
    {
        return Err(invalid("invalid fold, rate or second OOD batch"));
    }
    let code = match (FAMILY, projected_width) {
        ("elliptic", None) => CodeConfig::Augmented {
            checks,
            spacing,
            window,
            stride,
            dimension,
        },
        ("scalar-johnson-ood", None) => CodeConfig::ReedSolomon,
        ("projected-self", Some(width)) => CodeConfig::Projected { width },
        _ => return Err(invalid("expected a width for every projected round only")),
    };
    if !matches!(code, CodeConfig::Augmented { .. })
        && [checks, spacing, window, stride, dimension] != [0, 0, 0, 1, 0]
    {
        return Err(invalid("unexpected elliptic parameters"));
    }
    Ok(RoundConfig {
        geometry: RoundGeometry {
            k,
            n,
            fold_arity: 1 << fold_bits,
        },
        queries,
        ood_samples,
        code,
        list_bits,
        agreement,
    })
}

pub(super) fn canonical_plan(num_variables: usize, rounds: &[RoundConfig]) -> String {
    let initial = rounds[0].geometry.rate_denominator().ilog2();
    let mut line = format!("{FAMILY}\t{num_variables}\t{initial}");
    for round in rounds {
        let fold = round.geometry.fold_bits();
        let rate = round.geometry.rate_denominator().ilog2();
        let RoundConfig {
            geometry: RoundGeometry { k, n, .. },
            code,
            list_bits,
            ood_samples,
            queries,
            agreement,
            ..
        } = *round;
        let [checks, spacing, window, stride, dimension] = match code {
            CodeConfig::Augmented {
                checks,
                spacing,
                window,
                stride,
                dimension,
            } => [checks, spacing, window, stride, dimension],
            _ => [0, 0, 0, 1, 0],
        };
        write!(line,"\t{fold},{rate},{k},{n},{checks},{spacing},{window},{stride},{list_bits},{dimension},{ood_samples},0,{queries},{agreement},0/0/0/0").unwrap();
    }
    line
}
