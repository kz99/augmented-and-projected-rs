//! A k × fold_arity matrix in row-major order. Columns are interleaves.
//! Evaluation contracts the k rows. Folding contracts the interleaves.
use super::{E, RoundGeometry};
use p3_field::PrimeCharacteristicRing;

// SAFETY: matches ood.cpp and arithmetic.cpp. Dimensions are size_t
// and the field matrices use contiguous, row-major 128-bit elements.
unsafe extern "C" {
    fn pcs_evaluate_many(
        message: *const E,
        points: *const E,
        vars: usize,
        interleaves: usize,
        count: usize,
        answers: *mut E,
    );
    fn pcs_fold_interleaves(
        message: *const E,
        coefficients: *const E,
        out: *mut E,
        k: usize,
        interleaves: usize,
    );
}

pub(crate) struct InterleavedMessage<'a> {
    symbols: &'a [E],
    geometry: RoundGeometry,
}

impl<'a> InterleavedMessage<'a> {
    pub(crate) fn new(symbols: &'a [E], geometry: RoundGeometry) -> Self {
        assert_eq!(symbols.len(), geometry.message_len());
        assert!(geometry.k.is_power_of_two() && geometry.k > 1);
        assert_eq!(geometry.fold_arity, 16);
        Self { symbols, geometry }
    }

    pub(crate) fn symbols(&self) -> &[E] {
        self.symbols
    }

    pub(crate) fn evaluate(&self, point: &[E]) -> Vec<E> {
        assert_eq!(point.len(), self.geometry.log_k());
        self.evaluate_many(point)
    }

    /// Points and answers are contiguous in point order, one answer per interleave.
    pub(crate) fn evaluate_many(&self, points: &[E]) -> Vec<E> {
        let vars = self.geometry.log_k();
        let interleaves = self.geometry.fold_arity;
        assert!(points.len().is_multiple_of(vars));
        let count = points.len() / vars;
        let mut answers = E::zero_vec(count * interleaves);
        if count != 0 {
            // SAFETY: the matrix and point dimensions are checked above. Each
            // point writes one complete row in the exclusive answer buffer.
            unsafe {
                pcs_evaluate_many(
                    self.symbols.as_ptr(),
                    points.as_ptr(),
                    vars,
                    interleaves,
                    count,
                    answers.as_mut_ptr(),
                );
            }
        }
        answers
    }

    pub(crate) fn fold(&self, coefficients: &[E]) -> Vec<E> {
        let RoundGeometry { k, fold_arity, .. } = self.geometry;
        assert_eq!(coefficients.len(), fold_arity);
        let mut folded = E::zero_vec(k);
        // SAFETY: each of k complete rows writes one symbol to folded.
        unsafe {
            pcs_fold_interleaves(
                self.symbols.as_ptr(),
                coefficients.as_ptr(),
                folded.as_mut_ptr(),
                k,
                fold_arity,
            );
        }
        folded
    }
}
