//! One weight source and file format for encoders and both PCS roles.
use super::{CodeConfig, CodeSpec, spec::invalid};
use std::{
    fs::{self, File},
    io::{self, Read},
    path::Path,
    sync::Arc,
};
/// A completed step of plan construction, reported to optional observers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetupPhase {
    /// Build the transform for the round’s domain.
    FftPlan,
    /// Convert Aug-RS window coefficients to the representation used by the FFT.
    NormalizeWeights,
    /// Prepare Aug-RS tables for encoding interleaved messages.
    ProverPreprocessing,
    /// Prepare Aug-RS tables for evaluating claims at queried positions.
    VerifierPreprocessing,
}

/// How to choose the public linear map. To reuse the same random map, retain
/// its [`CodeSetup`] or save and reload its weights. A new draw changes the code.
#[derive(Clone, Copy)]
pub enum WeightSource<'a> {
    /// Ordinary RS has no public weight tables.
    None,
    /// Read the table for these parameters from an existing directory.
    Directory(&'a Path),
    /// Sample fresh coefficients from the operating system. RS skips this step.
    Random {
        /// If set, create the directory as needed and fail if the table already exists.
        save_to: Option<&'a Path>,
    },
}

// Native projection plans borrow this aligned allocation until the plan is dropped.
#[derive(Clone)]
pub(crate) struct PublicWeights(pub Arc<Vec<u64>>);

impl PublicWeights {
    fn layout(spec: CodeSpec) -> (String, usize) {
        let CodeSpec { k, n, code } = spec;
        match code {
            CodeConfig::ReedSolomon => (String::new(), 0),
            CodeConfig::Projected { width } | CodeConfig::Projected128 { width } => {
                let bits = code.projection_bits().unwrap();
                (
                    format!("taps-{k}-{n}-{width}-{bits}.bin"),
                    n * (width - 1) * (bits / 64),
                )
            }
            CodeConfig::Augmented {
                checks,
                stride,
                window,
                ..
            } => (
                format!("{k}-{n}-{checks}-{stride}-{window}.bin"),
                2 * checks * window,
            ),
        }
    }
    fn read(spec: CodeSpec, source: WeightSource<'_>) -> io::Result<Self> {
        let (name, words) = Self::layout(spec);
        if words == 0 {
            return Ok(Self(Arc::default()));
        }
        let mut file = match source {
            WeightSource::None => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "this code requires public weights",
                ));
            }
            WeightSource::Directory(dir) => {
                let file = File::open(dir.join(&name))?;
                if file.metadata()?.len() != words as u64 * 8 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("wrong weight table size for {name}"),
                    ));
                }
                file
            }
            WeightSource::Random { .. } => File::open("/dev/urandom")?,
        };
        let mut table = vec![0u64; words];
        // SAFETY: the buffer is exclusive, u64 has no padding and all bit patterns are valid.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(table.as_mut_ptr().cast::<u8>(), words * 8) };
        file.read_exact(bytes)?;
        if let WeightSource::Random { save_to: Some(dir) } = source {
            use std::io::Write;
            fs::create_dir_all(dir)?;
            File::create_new(dir.join(name))?.write_all(bytes)?;
        }
        Ok(Self(Arc::new(table)))
    }
    pub(crate) fn bytes(&self) -> &[u8] {
        // SAFETY: the immutable buffer remains borrowed for the lifetime of this slice.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.0.len() * 8) }
    }
}

/// Fixed public coefficients for a single code. Clones share the same storage.
#[derive(Clone)]
pub struct CodeSetup {
    pub(super) spec: CodeSpec,
    pub(super) weights: PublicWeights,
}
impl CodeSetup {
    /// Read or sample the weights once. Call [`Self::prepare`] to build an encoder.
    pub fn new(spec: CodeSpec, source: WeightSource<'_>) -> io::Result<Self> {
        Ok(Self {
            spec,
            weights: PublicWeights::read(spec, source)?,
        })
    }
    /// Use existing table data in the native order of the weight files.
    /// RS takes an empty vector. Aug-RS takes `checks * window` pairs of words.
    /// PRS takes `n * (width - 1)` coefficients, omitting each leading one.
    /// Each coefficient uses one word at 64 bits or two at 128 bits, low word first.
    pub fn from_words(spec: CodeSpec, words: Vec<u64>) -> io::Result<Self> {
        if words.len() != PublicWeights::layout(spec).1 {
            return Err(invalid("wrong public weight count"));
        }
        Ok(Self {
            spec,
            weights: PublicWeights(Arc::new(words)),
        })
    }
    /// Dimensions and family to which these coefficients belong.
    pub fn spec(&self) -> CodeSpec {
        self.spec
    }
    /// Borrow the raw table in file order. This slice is empty for ordinary RS.
    pub fn weight_bytes(&self) -> &[u8] {
        self.weights.bytes()
    }
}
