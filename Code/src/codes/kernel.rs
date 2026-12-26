//! One native plan per code. The PCS uses these same kernels in its worker scope.
//!
//! The build script selects the Rust backend and the prefix of its C++ symbols.
//! For example, `code_encode_one` links to `projected_encode_one` in the PRS
//! package. The scalar entry point returns logical symbols. The 16-column
//! entry point writes native rows and can hash leaves in the same pass.
use super::*;
use p3_field::PrimeCharacteristicRing;
#[cfg(feature = "pcs")]
use std::borrow::Cow;
use std::{ffi::c_void, ptr::NonNull};
use weights::PublicWeights;
#[cfg_attr(backend = "rs", path = "rs.rs")]
#[cfg_attr(backend = "projected", path = "projected.rs")]
#[cfg_attr(backend = "elliptic", path = "elliptic.rs")]
mod backend;
pub use backend::FAMILY;
#[cfg(any(backend = "rs", backend = "projected"))]
#[path = "lifted.rs"]
mod lifted;
/// A prover stage includes both roles. A verifier-only stage has no prover methods.
pub(crate) struct Kernel<const PROVE: bool> {
    pub(crate) spec: CodeSpec,
    plan: NativePlan,
    #[cfg(not(backend = "rs"))]
    state: backend::State,
}

// SAFETY: native/build.rs links the matching backend for every symbol.
// On Apple silicon, E is transparent over u128 (C++ __uint128_t), usize
// matches size_t, and each digest is a contiguous array of 32 bytes.
unsafe extern "C" {
    #[link_name=concat!(env!("CODE_BACKEND"), "_encode_one")]
    fn code_encode_one(plan: *mut c_void, input: *const E, output: *mut E);
    #[link_name=concat!(env!("CODE_BACKEND"), "_encoder_drop")]
    fn encoder_drop(plan: *mut c_void);
    #[link_name=concat!(env!("CODE_BACKEND"), "_encode_rows")]
    fn code_encode_rows(
        plan: *mut c_void,
        input: *const E,
        output: *mut E,
        rows: usize,
        digests: *mut [u8; 32],
    );
    #[link_name=concat!(env!("CODE_BACKEND"), "_encoder_evaluate")]
    fn encoder_evaluate(
        plan: *mut c_void,
        input: *const E,
        indices: *const usize,
        count: usize,
        out: *mut E,
    );
    #[link_name=concat!(env!("CODE_BACKEND"), "_encoder_weights")]
    fn encoder_weights(
        plan: *const c_void,
        indices: *const usize,
        scales: *const E,
        count: usize,
        out: *mut E,
    );
}
// The handle owns the native allocation even during setup callbacks. It is
// dropped before backend::State, which may own a borrowed projection table.
struct NativePlan(NonNull<c_void>);
impl NativePlan {
    fn new(raw: *mut c_void) -> Self {
        Self(NonNull::new(raw).expect("native FFT plan"))
    }
    fn as_ptr(&self) -> *mut c_void {
        self.0.as_ptr()
    }
}
impl Drop for NativePlan {
    fn drop(&mut self) {
        // SAFETY: this non-cloneable handle owns one plan from this backend.
        // Its destructor runs once, before any borrowed weight storage drops.
        unsafe { encoder_drop(self.as_ptr()) }
    }
}

impl<const P: bool> Kernel<P> {
    // The elliptic plan releases the scalar reference after setup when possible.
    #[cfg(not(backend = "elliptic"))]
    #[cfg(feature = "pcs")]
    pub(crate) fn finish_setup(&mut self) {}

    #[cfg(not(backend = "projected"))]
    pub(crate) fn position(&self, logical: usize) -> usize {
        logical
    }

    // Only the projected code stores its rows in a different field basis.
    #[cfg(not(backend = "projected"))]
    #[cfg(feature = "pcs")]
    pub(crate) fn decode_rows<'a>(&self, rows: &'a [E]) -> Cow<'a, [E]> {
        Cow::Borrowed(rows)
    }

    pub(crate) fn check_indices(&self, indices: &[usize]) {
        assert!(indices.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(indices.last().is_none_or(|&i| i < self.spec.n));
    }
    pub(crate) fn evaluate(&self, input: &[E], indices: &[usize]) -> Vec<E> {
        self.check_indices(indices);
        assert_eq!(input.len(), self.spec.k);
        let mut out = E::zero_vec(indices.len());
        // SAFETY: the plan reads k symbols. All indices are in range, and
        // out has one writable symbol per index. No pointer escapes the call.
        unsafe {
            encoder_evaluate(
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
impl Kernel<true> {
    /// Both call sites supply a full row buffer. The optional second buffer
    /// enables the native fused leaf callback for PCS commitments.
    pub(crate) fn encode_rows(
        &self,
        message: &[E],
        values: &mut Vec<E>,
        mut leaves: Option<&mut Vec<[u8; 32]>>,
    ) {
        let n = self.spec.n;
        assert_eq!(message.len(), self.spec.k * LANES);
        values.clear();
        values.reserve(n * LANES);
        let hashes = leaves.as_mut().map_or(std::ptr::null_mut(), |buf| {
            buf.clear();
            buf.reserve(n);
            buf.as_mut_ptr()
        });
        // SAFETY: the message has k complete rows. The disjoint allocations
        // reserve n rows and optionally n digests (null disables hashing).
        // All native workers finish initializing those entries before set_len.
        unsafe {
            code_encode_rows(
                self.plan.as_ptr(),
                message.as_ptr(),
                values.as_mut_ptr(),
                LANES,
                hashes,
            );
            values.set_len(n * LANES);
            if let Some(buf) = leaves {
                buf.set_len(n);
            }
        }
    }
    pub(super) fn encode_one(&self, message: &[E]) -> Vec<E> {
        assert_eq!(message.len(), self.spec.k);
        let mut out = Vec::with_capacity(self.spec.n);
        // SAFETY: the live plan reads k symbols and initializes all n slots
        // of the separate allocation before set_len exposes them to Rust.
        unsafe {
            code_encode_one(self.plan.as_ptr(), message.as_ptr(), out.as_mut_ptr());
            out.set_len(self.spec.n);
        }
        out
    }
    pub(crate) fn transpose(&self, indices: &[usize], scales: &[E]) -> Vec<E> {
        self.check_indices(indices);
        assert_eq!(indices.len(), scales.len());
        let mut out = E::zero_vec(self.spec.k);
        if indices.is_empty() {
            return out;
        }
        // SAFETY: each checked index has a scale. The fresh accumulator
        // holds k initialized symbols, the length of a generator row.
        unsafe {
            encoder_weights(
                self.plan.as_ptr(),
                indices.as_ptr(),
                scales.as_ptr(),
                indices.len(),
                out.as_mut_ptr(),
            );
        }
        out
    }
}
impl<const P: bool> Kernel<P> {
    pub(super) fn check_lift(&self, terminal: &[E], point: &[E]) {
        assert!(point.len() <= self.spec.k.ilog2() as usize);
        assert_eq!(terminal.len(), self.spec.k >> point.len());
    }
    pub(crate) fn evaluate_lifted(
        &self,
        terminal: &[E],
        point: &[E],
        indices: &[usize],
        scales: &[E],
    ) -> E {
        self.check_indices(indices);
        assert_eq!(indices.len(), scales.len());
        self.check_lift(terminal, point);
        if indices.is_empty() {
            return E::ZERO;
        }
        self.lifted_sum(terminal, point, indices, scales)
    }
    #[cfg(feature = "pcs")]
    pub(crate) fn evaluate_terminal(&self, input: &[E], indices: &[usize]) -> Vec<E> {
        self.check_indices(indices);
        assert_eq!(input.len(), self.spec.k);
        self.terminal_values(input, indices)
    }
}
