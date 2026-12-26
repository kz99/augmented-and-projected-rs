//! Bind the same per-code public weights to the v1 transcript for both roles.
use super::{
    Execution, MerkleHash, OptimizationConfig, Pcs, PcsConfig, Prover, SetupPhase, Stage, Verifier,
    WeightSource, commitment,
};
use crate::{Code, CodeSetup, codes::Kernel};
use p3_symmetric::CryptographicHasher;
use std::{fmt::Write as _, io};

impl CodeSetup {
    /// Length and BLAKE3 digest of the public table, when this code has one.
    pub fn weight_digest(&self) -> Option<(usize, [u8; 32])> {
        let bytes = self.weight_bytes();
        (!bytes.is_empty()).then(|| (bytes.len(), MerkleHash.hash_slice(bytes)))
    }
}

/// A shared schedule and the chosen public code for each round.
/// Use the same parameters to prepare both roles. Prepared plans retain what they need.
pub struct PublicParameters {
    config: PcsConfig,
    tables: Vec<CodeSetup>,
    label: String,
    digests: Vec<(usize, [u8; 32])>,
}

/// Fix the public weights once per round and bind their digests to the transcript.
/// For a fresh setup, share the result or reload the saved tables on the other side.
pub fn setup(config: PcsConfig, source: WeightSource<'_>) -> io::Result<PublicParameters> {
    let mut tables = Vec::new();
    let mut digests = Vec::new();
    let mut suffix = String::new();
    for round in config.rounds() {
        let table = CodeSetup::new(round.code_spec()?, source)?;
        if let Some((size, digest)) = table.weight_digest() {
            for byte in digest {
                write!(suffix, "{byte:02x}").unwrap();
            }
            digests.push((size, digest));
        }
        tables.push(table);
    }
    let label = config.label(&suffix);
    Ok(PublicParameters {
        config,
        tables,
        label,
        digests,
    })
}

impl PublicParameters {
    /// Schedule shared by the prover and verifier.
    pub fn config(&self) -> &PcsConfig {
        &self.config
    }
    /// The exact code and public weights for a zero-based round index, or `None` if out of range.
    pub fn code_setup(&self, index: usize) -> Option<&CodeSetup> {
        self.tables.get(index)
    }
    /// Raw byte length and digest of each nonempty public table in round order.
    pub fn weight_digests(&self) -> &[(usize, [u8; 32])] {
        &self.digests
    }
    /// Total storage for the raw weights across all rounds, excluding derived tables.
    pub fn weight_bytes(&self) -> usize {
        self.digests.iter().map(|(size, _)| size).sum()
    }
}

/// Build reusable encoding and verification plans from fixed public parameters.
pub fn prover_preprocessing(params: &PublicParameters, options: OptimizationConfig) -> Prover {
    Prover::prepare_with(params, options, |_, _| {})
}
/// Prepare a standalone verifier, skipping the prover’s encoding tables.
pub fn verifier_preprocessing(params: &PublicParameters, options: OptimizationConfig) -> Verifier {
    Verifier::prepare_with(params, options, |_, _| {})
}

impl Prover {
    /// The callback reports completed phases and their message dimension.
    pub fn prepare_with(
        params: &PublicParameters,
        options: OptimizationConfig,
        done: impl FnMut(SetupPhase, usize),
    ) -> Self {
        Self::prepare_inspecting(params, options, done, |_| {})
    }
    /// Inspect each initialized encoder before the PCS releases scalar scratch.
    pub fn prepare_inspecting(
        params: &PublicParameters,
        options: OptimizationConfig,
        mut done: impl FnMut(SetupPhase, usize),
        mut inspect: impl FnMut(&Code),
    ) -> Self {
        prepare(params, options, |setup| {
            let code = setup.prepare_with(options, &mut done);
            inspect(&code);
            code.kernel
        })
    }
}
impl Verifier {
    /// Like [`verifier_preprocessing`], reporting each completed phase and its scalar dimension `k`.
    pub fn prepare_with(
        params: &PublicParameters,
        options: OptimizationConfig,
        mut done: impl FnMut(SetupPhase, usize),
    ) -> Self {
        prepare(params, options, |setup| setup.kernel(&options, &mut done))
    }
}
fn prepare<const P: bool>(
    params: &PublicParameters,
    options: OptimizationConfig,
    mut build: impl FnMut(&CodeSetup) -> Kernel<P>,
) -> Pcs<P> {
    options.validate();
    let _execution = Execution::enter(&options, options.workers);
    let mut codes = Vec::with_capacity(params.tables.len());
    for (&round, table) in params.config.rounds().iter().zip(&params.tables) {
        let mut code = build(table);
        code.finish_setup();
        codes.push(Stage {
            round,
            code,
            native_tree: options.tree_block.is_some(),
        });
    }
    Pcs {
        codes,
        mmcs: commitment::merkle_mmcs(),
        label: params.label.clone(),
        options,
    }
}
