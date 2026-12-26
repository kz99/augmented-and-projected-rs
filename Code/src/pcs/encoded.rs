//! Attach a Merkle tree to the same native rows returned by the standalone encoder.
use super::{
    E, MerkleHash, Mmcs, PrimaryTree, Root, RowOpening, Stage,
    commitment::{self, Compress, Hash},
    sha256_leaf::Sha256Leaf,
};
use crate::{
    Code,
    codes::{Kernel, LANES},
};
use p3_commit::Mmcs as _;
use p3_matrix::dense::RowMajorMatrix;

/// An encoded batch with leaf hashes and a complete Merkle tree.
pub struct CommittedRows {
    root: Root,
    tree: PrimaryTree,
}
impl CommittedRows {
    /// The 32-byte Merkle root of this batch. A full PCS commitment also includes OOD replies.
    pub fn root(&self) -> [u8; 32] {
        self.root.roots()[0]
    }
    /// Borrow the encoded rows in physical storage order and the backend’s field basis.
    pub fn native_values(&self) -> &[E] {
        &commitment::merkle_mmcs().get_matrices(&self.tree)[0].values
    }
}
impl Code {
    /// Commit one interleaved batch, without opening a polynomial.
    pub fn commit_rows(&self, message: &[E]) -> CommittedRows {
        let _scope = self.enter();
        let (root, tree) = commit_encoded(
            &self.kernel,
            message,
            self.options.tree_block.is_some(),
            || {},
        );
        CommittedRows { root, tree }
    }
}
impl Stage<true> {
    pub(super) fn commit_encoded(
        &self,
        message: &[E],
        encoded: impl FnOnce(),
    ) -> (Root, PrimaryTree) {
        commit_encoded(&self.code, message, self.native_tree, encoded)
    }
    pub(super) fn open_rows(
        &self,
        mmcs: &Mmcs,
        tree: &PrimaryTree,
        indices: &[usize],
    ) -> RowOpening {
        #[cfg(not(backend = "projected"))]
        {
            commitment::open_rows(mmcs, tree, indices)
        }
        #[cfg(backend = "projected")]
        {
            self.code.check_indices(indices);
            let (_, auth) = mmcs.open_multi_batch(indices, tree);
            let matrix = mmcs.get_matrices(tree)[0];
            let mut values = Vec::with_capacity(indices.len() * LANES);
            for &i in indices {
                let start = self.code.position(i) * LANES;
                values.extend_from_slice(&matrix.values[start..start + LANES]);
            }
            RowOpening { values, auth }
        }
    }
}
fn commit_encoded(
    code: &Kernel<true>,
    message: &[E],
    native_tree: bool,
    encoded: impl FnOnce(),
) -> (Root, PrimaryTree) {
    let mut values = Vec::new();
    let mut digests = Vec::new();
    code.encode_rows(message, &mut values, Some(&mut digests));
    encoded();
    let matrix = RowMajorMatrix::new(values, LANES);
    #[cfg(backend = "rs")]
    let tree = if native_tree {
        fast_tree(matrix, digests)
    } else {
        standard_tree(matrix, digests)
    };
    #[cfg(not(backend = "rs"))]
    let tree = {
        let _ = native_tree;
        standard_tree(matrix, digests)
    };
    (tree.cap(0), tree)
}
fn standard_tree(matrix: RowMajorMatrix<E>, digests: Vec<[u8; 32]>) -> PrimaryTree {
    PrimaryTree::new_over_leaf_digests::<E, u8, _, _>(
        &Hash::new(Sha256Leaf),
        &Compress::new(MerkleHash),
        matrix,
        digests,
    )
}
#[cfg(backend = "rs")]
fn fast_tree(matrix: RowMajorMatrix<E>, digests: Vec<[u8; 32]>) -> PrimaryTree {
    // SAFETY: hash.cpp takes one pointer per level and a size_t leaf count.
    // Each array of 32-byte digests is contiguous with byte alignment.
    unsafe extern "C" {
        fn pcs_build_tree(levels: *const *mut [u8; 32], n: usize);
    }
    let n = digests.len();
    let levels = n.ilog2() as usize;
    let mut layers = Vec::with_capacity(levels + 1);
    layers.push(digests);
    for level in 1..=levels {
        layers.push(Vec::with_capacity(n >> level));
    }
    let pointers: Vec<_> = layers.iter_mut().map(|x| x.as_mut_ptr()).collect();
    // SAFETY: the first layer holds n digests. Native code writes each
    // parent once and finishes all layers before returning.
    unsafe {
        pcs_build_tree(pointers.as_ptr(), n);
        for (level, row) in layers.iter_mut().enumerate().skip(1) {
            row.set_len(n >> level);
        }
    }

    PrimaryTree::from_complete_layers(matrix, layers)
}
