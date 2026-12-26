//! Prover and verifier evaluate the same quadratic after every challenge.
use super::{E, Transcript};
use p3_field::PrimeCharacteristicRing;

/// For g(X) = a + bX + cX² in characteristic two, the incoming sum
/// g(0) + g(1) equals b + c. The prover sends [a, c], so both sides can
/// recover b and replace the running sum with g(gamma).
fn advance(tr: &mut Transcript, coeffs: [E; 2], sum: &mut E) -> E {
    let gamma = tr.sumcheck_challenge(&coeffs);
    *sum = coeffs[0] + gamma * (*sum + (E::ONE + gamma) * coeffs[1]);
    gamma
}

// SAFETY: native/sumcheck.cpp uses size_t pair counts and pointers to E.
// A null next_coeff skips the final coefficient calculation.
unsafe extern "C" {
    fn pcs_sumcheck_coefficients(a: *const E, w: *const E, pairs: usize, coeff: *mut E);
    fn pcs_sumcheck_fold_and_next(
        a: *const E,
        w: *const E,
        next_a: *mut E,
        next_w: *mut E,
        pairs: usize,
        gamma: *const E,
        next_coeff: *mut E,
    );
}
pub(crate) fn sumcheck_accept(tr: &mut Transcript, round: &[[E; 2]], mut sum: E) -> (Vec<E>, E) {
    tr.start_sumcheck();
    let mut point = Vec::with_capacity(round.len());
    for &coeffs in round {
        let gamma = advance(tr, coeffs, &mut sum);
        point.push(gamma);
    }
    point.reverse();
    (point, sum)
}

pub(crate) fn sumcheck_prove(
    tr: &mut Transcript,
    rounds: usize,
    message: &mut Vec<E>,
    weights: &mut Vec<E>,
    mut sum: E,
) -> (Vec<[E; 2]>, Vec<E>, E) {
    tr.start_sumcheck();
    assert_eq!(message.len(), weights.len());
    assert!(
        message.len().is_power_of_two() && (1..=message.len().ilog2() as usize).contains(&rounds)
    );
    let mut sent = Vec::with_capacity(rounds);
    let mut point = Vec::with_capacity(rounds);
    let mut next_message = Vec::with_capacity(message.len() / 2);
    let mut next_weights = Vec::with_capacity(weights.len() / 2);
    let mut coeffs = [E::ZERO; 2];

    // SAFETY: both tables have the same even length. The first polynomial
    // has two explicit coefficients. Later polynomials are fused with folding.
    unsafe {
        pcs_sumcheck_coefficients(
            message.as_ptr(),
            weights.as_ptr(),
            message.len() / 2,
            coeffs.as_mut_ptr(),
        );
    }
    for level in 0..rounds {
        sent.push(coeffs);
        let gamma = advance(tr, coeffs, &mut sum);
        point.push(gamma);
        let pairs = message.len() / 2;
        let next_coeffs = if level + 1 == rounds {
            std::ptr::null_mut()
        } else {
            coeffs.as_mut_ptr()
        };
        // SAFETY: the buffers are disjoint and sized for at least pairs
        // symbols. The kernel writes both complete halves before set_len.
        // Each swap leaves the larger allocation available as scratch.
        // The final round skips the next polynomial via the null pointer.
        unsafe {
            pcs_sumcheck_fold_and_next(
                message.as_ptr(),
                weights.as_ptr(),
                next_message.as_mut_ptr(),
                next_weights.as_mut_ptr(),
                pairs,
                &gamma,
                next_coeffs,
            );
            next_message.set_len(pairs);
            next_weights.set_len(pairs);
        }
        std::mem::swap(message, &mut next_message);
        std::mem::swap(weights, &mut next_weights);
    }
    point.reverse();
    (sent, point, sum)
}
