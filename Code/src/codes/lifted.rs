//! RS and projected RS evaluate the lifted message only at queried positions.
use super::*;
use crate::native;
// SAFETY: the RS encoder and PRS verifier export this same C signature.
// The backend prefix pairs the entry point with its own opaque plan type.
unsafe extern "C" {
    #[link_name=concat!(env!("CODE_BACKEND"), "_lifted")]
    fn pcs_lifted(
        plan: *const c_void,
        terminal: *const E,
        terminal_len: usize,
        point: *const E,
        folded: usize,
        indices: *const usize,
        count: usize,
        out: *mut E,
    );
}
impl<const P: bool> Kernel<P> {
    pub(super) fn lifted_sum(
        &self,
        terminal: &[E],
        point: &[E],
        indices: &[usize],
        scales: &[E],
    ) -> E {
        native::dot_product(&self.lifted(terminal, point, indices), scales)
    }
    #[cfg(feature = "pcs")]
    pub(super) fn terminal_values(&self, input: &[E], indices: &[usize]) -> Vec<E> {
        self.lifted(input, &[], indices)
    }
    pub(in crate::codes) fn lifted(
        &self,
        terminal: &[E],
        point: &[E],
        indices: &[usize],
    ) -> Vec<E> {
        let mut values = E::zero_vec(indices.len());
        // SAFETY: a live plan and a factored coefficient table with
        // the matching size. One value is returned for each valid index.
        unsafe {
            pcs_lifted(
                self.plan.as_ptr(),
                terminal.as_ptr(),
                terminal.len(),
                point.as_ptr(),
                point.len(),
                indices.as_ptr(),
                indices.len(),
                values.as_mut_ptr(),
            );
        }
        values
    }
}
