//! Public protocol messages. Only the wire adapter needs the v1 grouping by field.
use super::{E, MerkleProof, Root};

/// Public commitment to one round. The transcript derives the out-of-domain
/// points from the root before observing the replies.
#[derive(Clone)]
pub struct Commitment {
    /// Merkle root over the encoded rows.
    pub root: Root,
    /// One group of 16 multilinear evaluations per sampled point, in column order.
    pub ood_replies: Vec<E>,
}

/// One Merkle multiproof for the distinct indices derived from the transcript.
#[derive(Clone)]
pub struct RowOpening {
    /// Rows in increasing query-index order, 16 symbols each. PRS uses its native basis.
    pub values: Vec<E>,
    /// Sibling hashes shared across the opened rows.
    pub auth: MerkleProof,
}

/// Sumcheck transcript for a fold. The running sum determines the omitted linear coefficient.
#[derive(Clone)]
pub struct FoldProof {
    /// Constant and quadratic coefficients for each binary sumcheck round.
    pub round: Vec<[E; 2]>,
}

/// Transition between two consecutive commitments, in protocol order.
#[derive(Clone)]
pub struct SwitchProof {
    /// Commit to the folded message under the next code before drawing current queries.
    pub next_commitment: Commitment,
    /// Authenticated against the previous commitment.
    pub opening: RowOpening,
    /// Reduce the batched claims to one residual for the next round.
    pub sumcheck: FoldProof,
}

/// Opening for a single evaluation. The original commitment, point and claimed
/// value are separate arguments to [`crate::Pcs::verify`].
#[derive(Clone)]
pub struct Proof {
    /// One evaluation per original column at the point’s first `log₂(k)` coordinates.
    pub parent_values: Vec<E>,
    /// One transition per adjacent pair of rounds, starting with the original round.
    pub switches: Vec<SwitchProof>,
    /// The 256 symbols remaining after the final fold, in multilinear table order.
    pub terminal: Vec<E>,
    /// Rows authenticated against the last commitment after revealing the terminal.
    pub terminal_opening: RowOpening,
}
