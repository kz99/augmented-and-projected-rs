use p3_symmetric::CryptographicHasher;

// SAFETY: hash.cpp takes byte pointers, a uint32_t length per message
// and a size_t batch count. Each digest occupies exactly 32 bytes.
unsafe extern "C" {
    fn pcs_sha256_one(input: *const u8, len: u32, output: *mut u8);
    fn pcs_sha256_many(input: *const u8, count: usize, len: u32, output: *mut u8);
}

#[derive(Clone, Copy, Debug)]
pub struct Sha256Leaf;

impl CryptographicHasher<u8, [u8; 32]> for Sha256Leaf {
    const LANES: usize = 2;

    fn hash_iter<I: IntoIterator<Item = u8>>(&self, input: I) -> [u8; 32] {
        self.hash_slice(&input.into_iter().collect::<Vec<_>>())
    }

    fn hash_slice(&self, input: &[u8]) -> [u8; 32] {
        let len = u32::try_from(input.len()).expect("SHA-256 leaf exceeds the native length limit");
        let mut digest = [0; 32];
        // SAFETY: the slice has len bytes and digest has the 32 writable output bytes.
        unsafe { pcs_sha256_one(input.as_ptr(), len, digest.as_mut_ptr()) };
        digest
    }

    fn hash_many(&self, input: &[u8], out: &mut [[u8; 32]]) {
        if out.is_empty() {
            return;
        }
        if input.is_empty() {
            out.fill(self.hash_slice(input));
            return;
        }
        assert!(input.len().is_multiple_of(out.len()));
        let len = u32::try_from(input.len() / out.len())
            .expect("SHA-256 leaf exceeds the native length limit");
        // SAFETY: input contains exactly out.len() messages of len bytes.
        unsafe {
            pcs_sha256_many(input.as_ptr(), out.len(), len, out.as_mut_ptr().cast());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_sha256_matches_common_crypto() {
        for len in [0, 32, 63, 64, 127, 128, 129, 256, 512, 1024, 1025] {
            for count in [0, 1, 2, 3, 5, 16, 127] {
                let data: Vec<u8> = (0..len * count)
                    .map(|i| (i * 17 + i / 13 + i / 331) as u8)
                    .collect();
                let mut batched = vec![[0; 32]; count];
                Sha256Leaf.hash_many(&data, &mut batched);
                for (i, digest) in batched.iter().enumerate() {
                    assert_eq!(
                        *digest,
                        Sha256Leaf.hash_slice(&data[i * len..(i + 1) * len])
                    );
                }
            }
        }
    }
}
