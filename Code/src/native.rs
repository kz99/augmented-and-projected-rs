//! Shared contractions for the prover and verifier.
use crate::E;
use p3_field::PrimeCharacteristicRing;

// SAFETY: matches arithmetic.cpp and multilinear.cpp. The C routines
// receive contiguous 128-bit field elements and size_t counts.
unsafe extern "C" {
    fn pcs_dot_product(a: *const E, b: *const E, size: usize, out: *mut E);
    #[cfg(feature = "pcs")]
    fn pcs_add_terms_factored(
        points: *const E,
        scales: *const E,
        vars: usize,
        count: usize,
        out: *mut E,
    );
}

pub(crate) fn dot_product(a: &[E], b: &[E]) -> E {
    assert_eq!(a.len(), b.len());
    let mut result = E::ZERO;
    // SAFETY: both slices have the declared length and the scalar output is writable.
    unsafe { pcs_dot_product(a.as_ptr(), b.as_ptr(), a.len(), &mut result) };
    result
}

/// Add a linear combination of equality tables. Points are contiguous in scale order.
#[cfg(feature = "pcs")]
pub(crate) fn add_terms(weights: &mut [E], points: &[E], scales: &[E]) {
    let k = weights.len();
    assert!(k.is_power_of_two() && k >= 4);
    let vars = k.ilog2() as usize;
    assert_eq!(points.len(), scales.len() * vars);
    if !scales.is_empty() {
        // SAFETY: there is one scale per point, and k multiple-of-four writable entries.
        unsafe {
            pcs_add_terms_factored(
                points.as_ptr(),
                scales.as_ptr(),
                vars,
                scales.len(),
                weights.as_mut_ptr(),
            );
        }
    }
}
