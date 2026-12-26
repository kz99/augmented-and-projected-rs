//! Additive RS has no public weights.
use super::*;
/// Identifier used in the first column of a v1 plan for this package.
pub const FAMILY: &str = "scalar-johnson-ood";
// SAFETY: protocols/rs/encoder.cpp takes two 32-bit ints and returns an opaque plan.
unsafe extern "C" {
    fn rs_fft_plan(k: i32, n: i32) -> *mut c_void;
}
impl<const P: bool> Kernel<P> {
    pub(crate) fn new(
        spec: CodeSpec,
        _weights: PublicWeights,
        _options: &OptimizationConfig,
        done: &mut impl FnMut(SetupPhase, usize),
    ) -> Self {
        debug_assert_eq!(spec.code, CodeConfig::ReedSolomon);
        // SAFETY: CodeSpec bounds the two powers of two by 2^24, so both
        // fit in i32. NativePlan takes sole ownership of the new allocation.
        let plan = NativePlan::new(unsafe { rs_fft_plan(spec.k as i32, spec.n as i32) });
        done(SetupPhase::FftPlan, spec.k);
        Self { spec, plan }
    }
}
