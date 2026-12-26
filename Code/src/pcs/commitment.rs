//! Merkle commitments, out-of-domain replies and row authentication.
use super::merkle_hash::MerkleHash;
use super::sha256_leaf::Sha256Leaf;
use super::{
    Commitment, E, RoundConfig, RoundGeometry, RowOpening, Stage, Transcript,
    interleaved::InterleavedMessage,
};
use p3_commit::Mmcs as _;
use p3_matrix::{Dimensions, dense::RowMajorMatrix};
use p3_merkle_tree::{MerkleTreeMmcs, PrunedMerklePaths};
use p3_symmetric::{CompressionFunctionFromHasher, MerkleCap, SerializingHasher};

pub(crate) type Hash = SerializingHasher<Sha256Leaf>;
pub(crate) type Compress = CompressionFunctionFromHasher<MerkleHash, 2, 32>;
pub(crate) type Mmcs = MerkleTreeMmcs<E, u8, Hash, Compress, 2, 32>;
pub(crate) type PrimaryTree = <Mmcs as p3_commit::Mmcs<E>>::ProverData<RowMajorMatrix<E>>;
pub type Root = MerkleCap<E, [u8; 32]>;
pub type MerkleProof = PrunedMerklePaths<u8, 32>;

pub(crate) fn merkle_mmcs() -> Mmcs {
    Mmcs::new(Hash::new(Sha256Leaf), Compress::new(MerkleHash), 0)
}

/// Each sampled point has one reply per interleave.
pub(crate) struct OodBatch {
    points: Vec<E>,
    replies: Vec<E>,
    geometry: RoundGeometry,
}
impl OodBatch {
    pub(crate) fn rows(&self) -> impl Iterator<Item = (&[E], &[E])> {
        self.points
            .chunks_exact(self.geometry.log_k())
            .zip(self.replies.chunks_exact(self.geometry.fold_arity))
    }

    pub(super) fn into_parts(self) -> (RoundGeometry, Vec<E>, Vec<E>) {
        (self.geometry, self.points, self.replies)
    }

    // The prover computes the replies. The verifier reads them from the commitment.
    fn exchange(
        tr: &mut Transcript,
        round: &RoundConfig,
        root: &Root,
        reply: impl FnOnce(&[E]) -> Vec<E>,
    ) -> Self {
        tr.observe_commitment(root);
        let points = tr.sample_ood_points(round);
        let replies = reply(&points);
        tr.observe_ood_replies(&replies);
        Self {
            points,
            replies,
            geometry: round.geometry,
        }
    }
}

pub(crate) fn commit_round(
    tr: &mut Transcript,
    stage: &Stage<true>,
    message: &InterleavedMessage<'_>,
    encoded: impl FnOnce(),
) -> (Commitment, PrimaryTree, OodBatch) {
    let (root, tree) = stage.commit_encoded(message.symbols(), encoded);
    let ood = OodBatch::exchange(tr, &stage.round, &root, |p| message.evaluate_many(p));
    let commitment = Commitment {
        root,
        ood_replies: ood.replies.clone(),
    };
    (commitment, tree, ood)
}

pub(crate) fn accept_commitment(
    tr: &mut Transcript,
    round: &RoundConfig,
    commitment: &Commitment,
) -> Option<OodBatch> {
    if commitment.ood_replies.len() != round.ood_samples * round.geometry.fold_arity
        || commitment.root.roots().len() != 1
    {
        return None;
    }
    Some(OodBatch::exchange(tr, round, &commitment.root, |_| {
        commitment.ood_replies.clone()
    }))
}

#[cfg(not(backend = "projected"))]
pub(crate) fn open_rows(mmcs: &Mmcs, tree: &PrimaryTree, indices: &[usize]) -> RowOpening {
    let (rows, auth) = mmcs.open_multi_batch(indices, tree);
    let values = rows
        .into_iter()
        .flat_map(|row| row.into_iter().next().unwrap())
        .collect();
    RowOpening { values, auth }
}

pub(crate) fn verify_rows(
    mmcs: &Mmcs,
    geometry: RoundGeometry,
    root: &Root,
    indices: &[usize],
    opening: &RowOpening,
) -> Option<()> {
    if opening.values.len() != indices.len() * geometry.fold_arity {
        return None;
    }
    let rows: Vec<_> = opening
        .values
        .chunks_exact(geometry.fold_arity)
        .map(|row| vec![row])
        .collect();
    let shape = Dimensions {
        height: geometry.n,
        width: geometry.fold_arity,
    };
    mmcs.verify_multi_batch(root, &[shape], indices, &rows, &opening.auth)
        .ok()
}
