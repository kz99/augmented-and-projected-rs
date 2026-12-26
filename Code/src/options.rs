/// Implementation choices. These do not enter the transcript.
#[derive(Debug, Clone, Copy)]
pub struct OptimizationConfig {
    /// Worker limit for setup, standalone encoding, committing and opening.
    pub workers: Workers,
    /// Worker limit for proof verification. Defaults to one, independently of `workers`.
    pub verifier_workers: Workers,
    /// Target number of symbols per FFT tile.
    pub fft_tile: u32,
    /// Target size of a group of Aug-RS windows, in symbols. Zero disables grouping.
    pub window_tile: u32,
    /// RS only. Select native Merkle blocks of this size (a power of two ≥ 64).
    /// `None` uses the default tree builder.
    pub tree_block: Option<u32>,
    /// Split large additive FFTs into smaller subtrees for eight workers.
    pub split_rs: bool,
    /// Generate elliptic orbit coordinates in batches during setup.
    pub batch_orbit: bool,
    /// Use the accelerated calculation of elliptic FFT scale factors.
    pub fast_scales: bool,
    /// Cross-check accelerated orbit calculations against the reference during setup.
    pub compare_orbit: bool,
    /// Physical strips for large PRS transforms (16 or 64). Independent of projection width.
    pub projection_strips: usize,
    /// Prepare paired contributions for overlapping Aug-RS windows.
    pub paired_windows: bool,
    /// Use the tensor structure of the remaining challenges in Aug-RS verification.
    pub tensor_verify: bool,
    /// Precompute the Aug-RS generator for the 256-symbol terminal round.
    pub terminal_lookup: bool,
}

/// Worker limits supported by the native routines. Small jobs can use fewer workers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Workers {
    /// Run serially on the calling thread.
    One = 1,
    /// Allow up to eight workers.
    Eight = 8,
}

impl Default for OptimizationConfig {
    fn default() -> Self {
        Self {
            workers: Workers::One,
            verifier_workers: Workers::One,
            fft_tile: 65536,
            window_tile: 65536,
            tree_block: None,
            split_rs: false,
            batch_orbit: true,
            fast_scales: true,
            compare_orbit: false,
            projection_strips: 16,
            paired_windows: false,
            tensor_verify: false,
            terminal_lookup: false,
        }
    }
}

impl OptimizationConfig {
    pub(crate) fn validate(&self) {
        assert!(matches!(self.projection_strips, 16 | 64));
        assert!(
            self.tree_block
                .is_none_or(|n| n >= 64 && n.is_power_of_two())
        );
        assert!(self.fft_tile <= i32::MAX as u32 && self.window_tile <= i32::MAX as u32);
    }
}
