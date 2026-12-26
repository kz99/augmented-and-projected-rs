//! Ligerito polynomial commitments over the binary field with 128-bit symbols.
//! Each package selects one code family and shares the same protocol.
mod claims;
mod commitment;
mod config;
mod encoded;
mod interleaved;
mod merkle_hash;
mod multilinear;
mod proof;
mod prover;
mod setup;
mod sha256_leaf;
mod sumcheck;
mod transcript;
mod verifier;
pub mod wire;

pub use config::{PcsConfig, RoundConfig, RoundGeometry};
pub use encoded::CommittedRows;
pub use merkle_hash::MerkleHash;
pub use multilinear::evaluate;
pub use proof::{Commitment, FoldProof, Proof, RowOpening, SwitchProof};
pub use prover::Committed;
pub use setup::{PublicParameters, prover_preprocessing, setup, verifier_preprocessing};

#[cfg(test)]
use crate::TowerLevel;
use crate::{E, Execution, OptimizationConfig, SetupPhase, WeightSource, Workers, codes, native};

struct Stage<const P: bool> {
    round: RoundConfig,
    code: codes::Kernel<P>,
    native_tree: bool,
}
impl<const P: bool> Stage<P> {
    fn geometry(&self) -> RoundGeometry {
        self.round.geometry
    }
}

use crate::multilinear::row_mle;
use commitment::{MerkleProof, Mmcs, PrimaryTree, Root};
use multilinear::Terminal;
#[cfg(test)]
use p3_field::PrimeCharacteristicRing;
use transcript::Transcript;

/// Both roles can check a proof. Only the prover has encoding and opening methods.
pub struct Pcs<const PROVE: bool> {
    codes: Vec<Stage<PROVE>>,
    mmcs: Mmcs,
    label: String,
    options: OptimizationConfig,
}
/// Prepared plan that can commit, open and verify. See [`prover_preprocessing`].
pub type Prover = Pcs<true>;
/// Prepared plan for verification alone. See [`verifier_preprocessing`].
pub type Verifier = Pcs<false>;

#[cfg(test)]
mod tests;

impl<const P: bool> Pcs<P> {
    fn switches(&self) -> impl Iterator<Item = (&Stage<P>, &Stage<P>)> {
        self.codes.iter().zip(self.codes.iter().skip(1))
    }
    fn terminal_round(&self) -> &Stage<P> {
        self.codes.last().expect("validated nonempty schedule")
    }
}
