use p3_symmetric::CryptographicHasher;

// SAFETY: merkle_blake3.c and hash.cpp use size_t for counts and byte
// lengths, with 32 consecutive bytes per digest.
unsafe extern "C" {
    fn pcs_blake3_one(input: *const u8, len: usize, out: *mut u8);
    fn pcs_blake3_many(input: *const u8, count: usize, len: usize, out: *mut u8);
}

/// BLAKE3 with 32-byte digests for internal Merkle nodes and public weight tables.
/// Row leaves use SHA-256.
#[derive(Clone, Copy, Debug)]
pub struct MerkleHash;

impl CryptographicHasher<u8, [u8; 32]> for MerkleHash {
    const LANES: usize = 4;

    fn hash_iter<I: IntoIterator<Item = u8>>(&self, input: I) -> [u8; 32] {
        self.hash_slice(&input.into_iter().collect::<Vec<_>>())
    }

    fn hash_slice(&self, input: &[u8]) -> [u8; 32] {
        let mut out = [0; 32];
        // SAFETY: the input is exactly len bytes and the digest needs 32 bytes.
        unsafe { pcs_blake3_one(input.as_ptr(), input.len(), out.as_mut_ptr()) };
        out
    }

    fn hash_many(&self, input: &[u8], out: &mut [[u8; 32]]) {
        if out.is_empty() {
            return;
        }
        assert!(input.len().is_multiple_of(out.len()));
        // SAFETY: each of the count input messages has len bytes. Every output is 32 bytes.
        unsafe {
            pcs_blake3_many(
                input.as_ptr(),
                out.len(),
                input.len() / out.len(),
                out.as_mut_ptr().cast(),
            )
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_hash_matches_blake3() {
        for len in [0, 16, 32, 64, 128, 256, 1024, 1025, 2048] {
            for count in [1, 3, 4, 19, 79] {
                let input: Vec<u8> = (0..len * count)
                    .map(|i| (i * 17 + i / 13 + i / 331) as u8)
                    .collect();
                let mut actual = vec![[0; 32]; count];
                MerkleHash.hash_many(&input, &mut actual);
                for (i, digest) in actual.iter().enumerate() {
                    assert_eq!(
                        *digest,
                        MerkleHash.hash_slice(&input[i * len..(i + 1) * len])
                    );
                }
            }
        }
    }
}
