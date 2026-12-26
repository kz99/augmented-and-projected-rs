//! The last variable is the low index bit throughout folding and evaluation.
use super::E;
use p3_field::{Field, PrimeCharacteristicRing};

/// Evaluate the multilinear extension of a Boolean table over the binary field.
/// The last coordinate selects between adjacent entries. Panics unless
/// `message.len() == 2^point.len()`.
pub fn evaluate<F: Field>(message: &[F], point: &[F]) -> F {
    evaluate_in_place(&mut message.to_vec(), point)
}
fn evaluate_in_place<F: Field>(work: &mut [F], point: &[F]) -> F {
    assert_eq!(work.len(), 1usize << point.len());
    let mut len = work.len();
    for &coordinate in point.iter().rev() {
        for i in 0..len / 2 {
            let left = work[2 * i];
            work[i] = left + coordinate * (work[2 * i + 1] + left);
        }
        len /= 2;
    }
    work[0]
}

// SAFETY: native/multilinear.cpp takes two read-only field arrays and
// one writable field element, all represented by 128-bit integers.
unsafe extern "C" {
    fn pcs_terminal_mle(values: *const E, point: *const E, out: *mut E);
}

/// Inherited and final OOD claims share the same terminal table.
pub(crate) struct Terminal<'a> {
    pub(crate) values: &'a [E],
    scratch: Vec<E>,
}
impl<'a> Terminal<'a> {
    pub(crate) fn new(values: &'a [E]) -> Self {
        Self {
            values,
            scratch: Vec::new(),
        }
    }
    pub(crate) fn variables(&self) -> usize {
        self.values.len().ilog2() as usize
    }
    pub(crate) fn evaluate(&mut self, point: &[E]) -> E {
        if self.values.len() == 256 {
            let point: &[E; 8] = point.try_into().expect("terminal point dimension");
            let mut value = E::ZERO;
            // SAFETY: the kernel reads 256 entries and eight coordinates, then writes one E.
            unsafe { pcs_terminal_mle(self.values.as_ptr(), point.as_ptr(), &mut value) };
            return value;
        }
        self.scratch.resize(self.values.len(), E::ZERO);
        self.scratch.copy_from_slice(self.values);
        evaluate_in_place(&mut self.scratch, point)
    }
}

#[cfg(test)]
#[test]
fn terminal_matches_scalar_folding() {
    use p3_binary_field::TowerLevel;

    for n in [7, 8, 9] {
        let values: Vec<_> = (0..1 << n)
            .map(|i| E::from_repr((i as u128 + 17).wrapping_mul(u128::MAX / 43)))
            .collect();
        let mut terminal = Terminal::new(&values);
        for seed in [0, 1, 7, 191] {
            let point: Vec<_> = (0..n)
                .map(|i| {
                    E::from_repr((seed as u128 * (i + 1) as u128).wrapping_mul(u128::MAX / 71))
                })
                .collect();
            assert_eq!(terminal.evaluate(&point), evaluate(&values, &point));
        }
    }
}
