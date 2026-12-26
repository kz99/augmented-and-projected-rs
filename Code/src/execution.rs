//! Scope native execution settings to one operation on the current thread.
//! The worker pool copies them to each job. No environment reads occur in kernels.
use crate::{OptimizationConfig, Workers};
use std::marker::PhantomData;
use std::rc::Rc;

#[repr(C)]
struct NativeSettings {
    workers: u32,
    fft_tile: u32,
    window_tile: u32,
    tree_block: u32,
    split_rs: u32,
    batch_orbit: u32,
    fast_scales: u32,
    compare_orbit: u32,
}

// SAFETY: NativeSettings matches the eight uint32_t fields in workers.hpp
// in order. The counter functions in workers.cpp return 32-bit unsigned values.
unsafe extern "C" {
    fn pcs_swap_settings(settings: *mut NativeSettings);
    fn pcs_dispatch_count() -> u32;
    fn pcs_peak_workers() -> u32;
}

#[must_use]
pub(crate) struct Execution {
    previous: NativeSettings,
    // Restore thread-local state on the same thread, including on early return.
    _local: PhantomData<Rc<()>>,
}
impl Execution {
    pub(crate) fn enter(opts: &OptimizationConfig, workers: Workers) -> Self {
        let mut previous = NativeSettings {
            workers: workers as u32,
            fft_tile: opts.fft_tile,
            window_tile: opts.window_tile,
            tree_block: opts.tree_block.unwrap_or_default(),
            split_rs: opts.split_rs.into(),
            batch_orbit: opts.batch_orbit.into(),
            fast_scales: opts.fast_scales.into(),
            compare_orbit: opts.compare_orbit.into(),
        };
        // SAFETY: the native function swaps a repr(C) record synchronously.
        unsafe { pcs_swap_settings(&mut previous) }
        Self {
            previous,
            _local: PhantomData,
        }
    }
}
impl Drop for Execution {
    fn drop(&mut self) {
        // SAFETY: this guard stays on the calling thread. The synchronous
        // swap borrows the saved settings exclusively for the duration of drop.
        unsafe { pcs_swap_settings(&mut self.previous) }
    }
}

/// Cumulative `(dispatch count, peak workers)` for the calling thread.
pub fn worker_activity() -> (u32, u32) {
    // SAFETY: both accessors only read initialized thread-local counters.
    unsafe { (pcs_dispatch_count(), pcs_peak_workers()) }
}
