//! The FFT borrows one or two native limbs per tap. Private rows are striped,
//! while Merkle and transcript indices remain in logical orbit order.
use super::*;
/// Identifier used in the first column of a v1 plan for this package.
pub const FAMILY: &str = "projected-self";
pub(super) struct State {
    weights: PublicWeights,
}
// SAFETY: matches protocols/projected/encoder.cpp. The plan is opaque,
// counts use size_t and public coefficients are arrays of uint64_t limbs.
unsafe extern "C" {
    fn projected_fft_plan(
        k: i32,
        n: i32,
        width: i32,
        strips: i32,
        weights: *const u64,
        len: usize,
    ) -> *mut c_void;
    fn projected_position(plan: *const c_void, logical: usize) -> usize;
    fn projected_decode_rows(src: *const E, dst: *mut E, len: usize);
}
impl<const P: bool> Kernel<P> {
    pub(crate) fn new(
        spec: CodeSpec,
        weights: PublicWeights,
        options: &OptimizationConfig,
        done: &mut impl FnMut(SetupPhase, usize),
    ) -> Self {
        let w = spec
            .code
            .projection_width()
            .expect("validated projected code");
        let strips = if !P {
            0
        } else if spec.n >= 32768 {
            options.projection_strips
        } else {
            16
        };
        assert_eq!(
            weights.0.len(),
            spec.n * (w - 1) * (spec.projection_bits().unwrap() / 64)
        );
        let plan = {
            // SAFETY: the validated dimensions fit i32. The check above
            // covers all taps. State keeps the immutable allocation alive
            // until after the plan drops, including on early exit from setup.
            NativePlan::new(unsafe {
                projected_fft_plan(
                    spec.k as i32,
                    spec.n as i32,
                    w as i32,
                    strips as i32,
                    weights.0.as_ptr(),
                    weights.0.len(),
                )
            })
        };
        done(SetupPhase::FftPlan, spec.k);
        Self {
            spec,
            plan,
            state: State { weights },
        }
    }
}
impl<const P: bool> Kernel<P> {
    pub(in crate::codes) fn decode_into(&self, rows: &[E], decoded: &mut [E]) {
        assert_eq!(rows.len(), decoded.len());
        // SAFETY: the slices have equal length and exclusive access to
        // decoded rules out overlap. The conversion retains neither pointer.
        unsafe {
            projected_decode_rows(rows.as_ptr(), decoded.as_mut_ptr(), rows.len());
        }
    }
    #[cfg(feature = "pcs")]
    pub(crate) fn decode_rows<'a>(&self, rows: &'a [E]) -> Cow<'a, [E]> {
        let mut decoded = E::zero_vec(rows.len());
        self.decode_into(rows, &mut decoded);
        Cow::Owned(decoded)
    }
}

impl Kernel<true> {
    pub(crate) fn position(&self, logical: usize) -> usize {
        debug_assert_eq!(self.state.weights.0.len() % self.spec.n, 0);
        // SAFETY: the caller checked logical < n. The live prover plan
        // maps that row to a physical position using its own strip count.
        unsafe { projected_position(self.plan.as_ptr(), logical) }
    }
}
