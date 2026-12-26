//! Elliptic Aug-RS uses one set of public window coefficients for both roles.
use super::*;
use crate::multilinear::row_mle;
/// Identifier used in the first column of a v1 plan for this package.
pub const FAMILY: &str = "elliptic";
pub(super) struct State {
    #[cfg(feature = "pcs")]
    lookup: bool,
    tensor: bool,
}
// SAFETY: matches the C entry points in protocols/elliptic/{plan,verifier}.cpp.
// The plan pointer is opaque. On this target int is i32 and bool is one byte.
unsafe extern "C" {
    fn elliptic_fft_plan(
        k: i32,
        n: i32,
        h: i32,
        stride: i32,
        spacing: i32,
        width: i32,
        reference: bool,
    ) -> *mut c_void;
    fn elliptic_bind_weights(plan: *mut c_void, weights: *const u64, words: usize);
    fn prover_preprocessing(plan: *mut c_void, paired: bool);
    fn verifier_preprocessing(plan: *mut c_void, tensor: bool, lookup: bool);
    fn pcs_elliptic_evaluate_tensor(
        plan: *const c_void,
        terminal: *const E,
        suffix: *const E,
        suffix_size: i32,
        point: *const E,
        indices: *const usize,
        scales: *const E,
        count: usize,
        output: *mut E,
    );
    #[cfg(feature = "pcs")]
    fn pcs_finish_elliptic_checks(plan: *mut c_void);
    #[cfg(feature = "pcs")]
    fn pcs_lookup_verifier_generator(
        plan: *const c_void,
        input: *const E,
        indices: *const usize,
        count: usize,
        out: *mut E,
    );
}
impl<const P: bool> Kernel<P> {
    pub(crate) fn new(
        spec: CodeSpec,
        weights: PublicWeights,
        options: &OptimizationConfig,
        done: &mut impl FnMut(SetupPhase, usize),
    ) -> Self {
        let CodeConfig::Augmented {
            checks: h,
            stride,
            spacing,
            window,
            ..
        } = spec.code
        else {
            unreachable!()
        };
        assert_eq!(weights.0.len(), 2 * h * window);
        let k = spec.k;
        let plan = {
            // SAFETY: CodeSpec validates the FFT and window dimensions, all
            // bounded by n ≤ 2^24. NativePlan owns the returned allocation.
            NativePlan::new(unsafe {
                elliptic_fft_plan(
                    k as i32,
                    spec.n as i32,
                    h as i32,
                    stride as i32,
                    spacing as i32,
                    window as i32,
                    P || k == 256,
                )
            })
        };
        done(SetupPhase::FftPlan, k);
        {
            // SAFETY: the fresh plan consumes exactly two u64 words per window
            // entry, checked above. It stores its own normalized coefficients.
            unsafe {
                elliptic_bind_weights(plan.as_ptr(), weights.0.as_ptr(), weights.0.len());
            }
        }
        done(SetupPhase::NormalizeWeights, k);
        let lookup = cfg!(feature = "pcs") && k == 256 && options.terminal_lookup;
        let tensor = options.tensor_verify;
        if P {
            // SAFETY: weights are bound and this plan is still private.
            // This call initializes the prover tables exactly once.
            unsafe { prover_preprocessing(plan.as_ptr(), options.paired_windows) }
            done(SetupPhase::ProverPreprocessing, k);
        }
        // SAFETY: the plan has normalized weights. Lookup is enabled only at
        // k = 256, where both roles allocated the required scalar scratch.
        unsafe { verifier_preprocessing(plan.as_ptr(), tensor, lookup) }
        done(SetupPhase::VerifierPreprocessing, k);
        Self {
            spec,
            plan,
            state: State {
                #[cfg(feature = "pcs")]
                lookup,
                tensor,
            },
        }
    }
    pub(super) fn lifted_sum(
        &self,
        terminal: &[E],
        point: &[E],
        indices: &[usize],
        scales: &[E],
    ) -> E {
        let eq = (!self.state.tensor).then(|| row_mle(point));
        let mut sum = E::ZERO;
        // SAFETY: check_lift ensures terminal.len() * 2^point.len() = k.
        // Tensor mode accepts a null suffix. Otherwise eq owns the complete
        // suffix until return. Each valid index has a scale and sum is writable.
        unsafe {
            pcs_elliptic_evaluate_tensor(
                self.plan.as_ptr(),
                terminal.as_ptr(),
                eq.as_ref()
                    .map_or(std::ptr::null(), |e| e.as_slice().as_ptr()),
                1 << point.len(),
                point.as_ptr(),
                indices.as_ptr(),
                scales.as_ptr(),
                indices.len(),
                &mut sum,
            );
        }
        sum
    }
    #[cfg(feature = "pcs")]
    pub(super) fn terminal_values(&self, input: &[E], indices: &[usize]) -> Vec<E> {
        if !self.state.lookup {
            return self.evaluate(input, indices);
        }
        let mut out = E::zero_vec(indices.len());
        // SAFETY: lookup implies an initialized n-by-k table. The caller
        // checked the k inputs and indices. Each selected row writes one E.
        unsafe {
            pcs_lookup_verifier_generator(
                self.plan.as_ptr(),
                input.as_ptr(),
                indices.as_ptr(),
                indices.len(),
                out.as_mut_ptr(),
            );
        }
        out
    }
}
impl<const P: bool> Kernel<P> {
    #[cfg(feature = "pcs")]
    pub(crate) fn finish_setup(&mut self) {
        if self.spec.k > 256 || self.state.lookup {
            // SAFETY: exclusive access after setup. No scalar view survives
            // this call. Only a terminal without lookup still needs that scratch.
            unsafe {
                pcs_finish_elliptic_checks(self.plan.as_ptr());
            }
        }
    }
}

impl Kernel<true> {
    pub(in crate::codes) fn lifted(
        &self,
        terminal: &[E],
        point: &[E],
        indices: &[usize],
    ) -> Vec<E> {
        if point.is_empty() {
            return self.evaluate(terminal, indices);
        }
        let equality = row_mle(point);
        let values: Vec<_> = terminal
            .iter()
            .flat_map(|x| equality.as_slice().iter().map(move |y| *x * *y))
            .collect();
        self.evaluate(&values, indices)
    }
}
