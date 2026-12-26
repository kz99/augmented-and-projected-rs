//! Shared v1 transcript transitions, in the order of a commitment and opening.
//! Empty observations represent the reserved v1 wire fields.
use super::{E, Root, RoundConfig, row_mle, wire::field_bytes};
use p3_binary_field::BinaryChallenger;
use p3_binary_field::TowerLevel;
use p3_challenger::{CanObserve, CanSample, CanSampleBits, HashChallenger};
use p3_keccak::Keccak256Hash;

#[derive(Clone)]
pub struct Transcript(BinaryChallenger<E, HashChallenger<u8, Keccak256Hash, 32>>);

impl Transcript {
    pub fn new(label: &[u8]) -> Self {
        let seed = [b"blake3-merkle:", label].concat();
        Self(BinaryChallenger::from_hasher(seed, Keccak256Hash))
    }

    pub fn observe_commitment(&mut self, root: &Root) {
        self.0.observe(root);
    }

    pub fn sample_ood_points(&mut self, round: &RoundConfig) -> Vec<E> {
        let variables = round.geometry.log_k();
        let count = round.ood_samples * variables;
        // Reserve one row for the original evaluation in the first batch.
        let mut points = Vec::with_capacity(count + variables);
        points.extend((0..count).map(|_| self.challenge()));
        points
    }

    pub fn observe_ood_replies(&mut self, replies: &[E]) {
        self.observe_slice(replies);
    }

    pub fn observe_statement(&mut self, point: &[E], value: E, parents: &[E]) {
        self.observe_slice(point);
        self.0.observe(value);
        self.observe_slice(parents);
        self.observe_reserved();
    }

    pub fn sample_fold_weights(&mut self, round: &RoundConfig) -> Vec<E> {
        // The first challenge folds the final variable. MLE points use the opposite order.
        let mut point = Vec::with_capacity(round.geometry.fold_bits());
        for level in 0..round.geometry.fold_bits() {
            self.0.observe(E::from_repr(level as u128));
            point.push(self.challenge());
        }
        point.reverse();
        row_mle(&point).into_evals()
    }

    pub fn sample_queries(&mut self, round: &RoundConfig) -> Vec<usize> {
        // Draw with replacement. Open a repeated position only once.
        let mut indices: Vec<_> = (0..round.queries)
            .map(|_| self.0.sample_bits(round.geometry.n.ilog2() as usize))
            .collect();
        indices.sort_unstable();
        indices.dedup();
        indices
    }

    pub fn observe_rows(&mut self, values: &[E]) {
        self.observe_slice(values);
    }

    pub fn start_sumcheck(&mut self) {
        self.observe_reserved();
    }

    pub fn sumcheck_challenge(&mut self, coeffs: &[E; 2]) -> E {
        self.observe_slice(coeffs);
        self.challenge()
    }

    pub fn terminal_queries(&mut self, terminal: &[E], round: &RoundConfig) -> Vec<usize> {
        self.observe_slice(terminal);
        self.sample_queries(round)
    }

    /// Preserve the empty observation at each reserved v1 wire field.
    fn observe_reserved(&mut self) {
        self.observe_slice(&[]);
    }

    pub fn challenge(&mut self) -> E {
        self.0.sample()
    }

    fn observe_slice(&mut self, values: &[E]) {
        self.0.observe_serialized_bytes(field_bytes(values));
    }
}
