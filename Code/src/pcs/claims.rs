//! One linear claim per code switch. The prover materializes its coefficients,
//! while the verifier evaluates it on the terminal and the remaining challenges.
use super::commitment::OodBatch;
use super::{E, RoundConfig, RowOpening, Stage, Terminal, Transcript, native, row_mle};
use p3_field::PrimeCharacteristicRing;

enum InheritedClaim<'a> {
    Evaluation {
        column_point: &'a [E],
        values: &'a [E],
    },
    Residual(E),
}

pub(crate) struct FoldState<'a> {
    pub fold_coefficients: Vec<E>,
    pub ood: OodBatch,
    inherited: InheritedClaim<'a>,
}

impl<'a> FoldState<'a> {
    pub fn parent(
        tr: &mut Transcript,
        round: &RoundConfig,
        ood: OodBatch,
        point: &'a [E],
        value: E,
        values: &'a [E],
    ) -> Self {
        tr.observe_statement(point, value, values);
        Self {
            fold_coefficients: tr.sample_fold_weights(round),
            ood,
            inherited: InheritedClaim::Evaluation {
                column_point: &point[..round.geometry.log_k()],
                values,
            },
        }
    }

    pub fn after_sumcheck(ood: OodBatch, challenge: &[E], residual: E) -> Self {
        Self {
            fold_coefficients: row_mle(challenge).into_evals(),
            ood,
            inherited: InheritedClaim::Residual(residual),
        }
    }

    pub fn residual(&self) -> Option<E> {
        match self.inherited {
            InheritedClaim::Evaluation { .. } => None,
            InheritedClaim::Residual(sum) => Some(sum),
        }
    }

    pub fn batch_claims<const P: bool>(
        self,
        tr: &mut Transcript,
        stage: &Stage<P>,
        indices: Vec<usize>,
        opening: &RowOpening,
    ) -> BatchedClaim {
        tr.observe_rows(&opening.values);
        // V1 samples the residual scale first, then the query scales, then
        // the original evaluation (if present) and the OOD evaluations.
        let mut sum = E::ZERO;
        let residual_scale = self.residual().map_or(E::ZERO, |value| {
            let scale = tr.challenge();
            sum += scale * value;
            scale
        });
        let mut add_row = |values: &[E]| {
            let scale = tr.challenge();
            sum += scale * native::dot_product(values, &self.fold_coefficients);
            scale
        };
        let decoded = stage.code.decode_rows(&opening.values);
        let query_scales = decoded
            .chunks_exact(stage.geometry().fold_arity)
            .map(&mut add_row)
            .collect();
        let original = match self.inherited {
            InheritedClaim::Evaluation {
                column_point,
                values,
            } => Some((column_point, add_row(values))),
            InheritedClaim::Residual(_) => None,
        };
        let evaluations = EvaluationBatch::new(self.ood, original, add_row);
        BatchedClaim {
            indices,
            query_scales,
            evaluations,
            residual_scale,
            sum,
        }
    }
}

/// One flat point matrix for the native contraction and the scalar verifier.
struct EvaluationBatch {
    points: Vec<E>,
    scales: Vec<E>,
    variables: usize,
}
impl EvaluationBatch {
    fn new(ood: OodBatch, original: Option<(&[E], E)>, scale: impl FnMut(&[E]) -> E) -> Self {
        let (geometry, mut points, replies) = ood.into_parts();
        let variables = geometry.log_k();
        let mut scales = Vec::with_capacity(
            replies.len() / geometry.fold_arity + usize::from(original.is_some()),
        );
        if let Some((point, weight)) = original {
            assert_eq!(point.len(), variables);
            points.splice(..0, point.iter().copied());
            scales.push(weight);
        }
        scales.extend(replies.chunks_exact(geometry.fold_arity).map(scale));
        assert_eq!(points.len(), variables * scales.len());
        Self {
            points,
            scales,
            variables,
        }
    }
    fn iter(&self) -> impl Iterator<Item = (&[E], &E)> {
        self.points.chunks_exact(self.variables).zip(&self.scales)
    }
    fn accumulate(&self, weights: &mut [E]) {
        assert_eq!(weights.len(), 1 << self.variables);
        native::add_terms(weights, &self.points, &self.scales);
    }
}

/// A claim that the dot product of the folded message and a weight vector
/// equals `sum`. Each queried row contributes a scaled generator row, each
/// evaluation contributes scaled equality weights, and a later switch also
/// inherits the previous sumcheck’s folded weights.
pub(crate) struct BatchedClaim {
    indices: Vec<usize>,
    query_scales: Vec<E>,
    evaluations: EvaluationBatch,
    residual_scale: E,
    pub sum: E,
}

impl BatchedClaim {
    pub fn prover_weights(&self, stage: &Stage<true>, residual_weights: Option<&[E]>) -> Vec<E> {
        let mut weights = stage.code.transpose(&self.indices, &self.query_scales);
        if let Some(previous) = residual_weights {
            assert_eq!(weights.len(), previous.len());
            for (dst, &src) in weights.iter_mut().zip(previous) {
                *dst += self.residual_scale * src;
            }
        }
        self.evaluations.accumulate(&mut weights);
        weights
    }

    /// Compute the same dot product after all remaining folds. By transposing
    /// the folds, the verifier can evaluate each contribution on
    /// `terminal ⊗ eq(folded_point)` and carry just one scalar between switches.
    pub fn evaluate<const P: bool>(
        &self,
        stage: &Stage<P>,
        terminal: &mut Terminal,
        folded_point: &[E],
        previous: E,
    ) -> E {
        let mut result = stage.code.evaluate_lifted(
            terminal.values,
            folded_point,
            &self.indices,
            &self.query_scales,
        );
        for (point, scale) in self.evaluations.iter() {
            let (terminal_point, suffix) = point.split_at(terminal.variables());
            debug_assert_eq!(suffix.len(), folded_point.len());
            // In characteristic two, eq(x,y) = 1 + x + y for one coordinate.
            let multiplier: E = suffix
                .iter()
                .zip(folded_point)
                .map(|(&x, &y)| E::ONE + x + y)
                .product();
            result += *scale * multiplier * terminal.evaluate(terminal_point);
        }
        result + self.residual_scale * previous
    }
}
