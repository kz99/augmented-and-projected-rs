//! The only adapter from the archived settings to typed library options.
#[cfg(backend = "elliptic")]
pub use pcs_elliptic as pcs;
#[cfg(backend = "projected")]
pub use pcs_projected as pcs;
#[cfg(backend = "rs")]
pub use pcs_rs as pcs;

use pcs::{OptimizationConfig, PcsConfig, PublicParameters, WeightSource, Workers};
use std::{
    env, fs, io,
    path::{Path, PathBuf},
    time::Instant,
};

pub fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}
pub fn hex_digest(digest: &[u8; 32]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn enabled(key: &str) -> bool {
    env::var_os(key).is_some()
}
pub fn number(key: &str) -> Option<u32> {
    env::var(key).ok().map(|text| {
        text.parse()
            .unwrap_or_else(|_| panic!("expected an integer for {key}"))
    })
}

pub fn projected_widths() -> io::Result<Vec<usize>> {
    let widths = match env::var("PROX_PROJECTED_WIDTH") {
        Ok(raw) => raw
            .split('/')
            .map(|width| {
                width.parse::<usize>().map_err(|_| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "expected slash-separated projection widths",
                    )
                })
            })
            .collect::<io::Result<Vec<_>>>()?,
        Err(_) => Vec::new(),
    };
    Ok(widths)
}

pub fn read_plan(path: &Path) -> io::Result<PcsConfig> {
    let config =
        PcsConfig::from_plan_with_widths(&fs::read_to_string(path)?, &projected_widths()?)?;
    match number("PROX_PROJECTED_TAP_BITS") {
        Some(bits) => config.with_projection_bits(bits as usize),
        None => Ok(config),
    }
}

pub fn options() -> OptimizationConfig {
    let workers = |key| match number(key).unwrap_or(1) {
        1 => Workers::One,
        8 => Workers::Eight,
        _ => panic!("expected one or eight workers"),
    };
    OptimizationConfig {
        workers: workers("PCS_WORKERS"),
        verifier_workers: workers("PCS_VERIFY_WORKERS"),
        fft_tile: number("PROX_EC20_TILE").unwrap_or(65536),
        window_tile: number("PROX_EC20_WINDOWS").unwrap_or(65536),
        tree_block: number("PROX_TREE"),
        split_rs: enabled("PROX_SCALAR_SPLIT"),
        batch_orbit: enabled("PROX_EC28_BATCH_SETUP"),
        fast_scales: enabled("PROX_EC28_FAST_SCALES"),
        compare_orbit: enabled("PROX_EC28_COMPARE_ORBIT"),
        projection_strips: number("PROX_PROJECTION_STRIPS").unwrap_or(16) as usize,
        paired_windows: enabled("PROX_AUG_PROVER_PREPROCESS"),
        tensor_verify: enabled("PCS_TENSOR_VERIFY"),
        terminal_lookup: enabled("PCS_TERMINAL_LOOKUP"),
    }
}

pub fn public_parameters(config: PcsConfig, sample: bool) -> io::Result<PublicParameters> {
    let dir = env::var_os("PCS_WEIGHTS").map(PathBuf::from);
    let save = env::var_os("PCS_EXPORT_WEIGHTS").map(PathBuf::from);
    let source = if sample {
        WeightSource::Random {
            save_to: save.as_deref(),
        }
    } else if let Some(path) = dir.as_deref() {
        WeightSource::Directory(path)
    } else {
        WeightSource::None
    };
    let params = pcs::setup(config, source)?;
    report_weights(params.weight_digests());
    Ok(params)
}

pub fn report_weights(digests: &[(usize, [u8; 32])]) {
    for (i, (size, digest)) in digests.iter().enumerate() {
        eprintln!("public-weights,{},{size},{}", i + 1, hex_digest(digest));
    }
}

/// Setup events are measured only by the command-line clients.
pub struct SetupTimer {
    start: Instant,
    phase_start: std::cell::Cell<Instant>,
    excluded: std::cell::Cell<f64>,
}
impl SetupTimer {
    pub fn start() -> Self {
        let now = Instant::now();
        Self {
            start: now,
            phase_start: std::cell::Cell::new(now),
            excluded: std::cell::Cell::new(0.),
        }
    }
    pub fn observer(&self) -> impl FnMut(pcs::SetupPhase, usize) + '_ {
        self.phase_start.set(Instant::now());
        |phase, k| {
            use pcs::SetupPhase::*;
            let elapsed = ms(self.phase_start.get());
            self.phase_start.set(Instant::now());
            let name = match phase {
                FftPlan => "fft-plan",
                NormalizeWeights => "normalize-weights",
                ProverPreprocessing => "prover-preprocessing",
                VerifierPreprocessing => "verifier-preprocessing",
            };
            eprintln!("{name},{k},{elapsed:.4}");
            self.phase_start.set(Instant::now());
        }
    }
    #[allow(dead_code)] // Only the prover runs a scalar reference check.
    pub fn exclude(&self, f: impl FnOnce()) {
        let start = Instant::now();
        f();
        self.excluded.set(self.excluded.get() + ms(start));
        self.phase_start.set(Instant::now());
    }
    pub fn elapsed(&self) -> f64 {
        ms(self.start) - self.excluded.get()
    }
}
