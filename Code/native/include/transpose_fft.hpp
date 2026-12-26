#pragma once
#include "elliptic_fft.hpp"

namespace ec_fft {
// Transpose of (a,b) -> (a + t b, a + (t+1)b). With sparse inputs
// an absent child may contain uninitialized memory. Never read it.
template <bool Lower = true, bool Upper = true, bool Accumulate = false, class Scale>
inline void transpose_block(const E *src, E *dst, int half, int count, const Scale &by) {
  for (int j = 0; j < count; ++j) {
    const E upper = Upper ? src[j + half] : E(0);
    const E sum = (Lower ? src[j] : E(0)) ^ upper;
    const E right = upper ^ scale_small(by, sum);
    if constexpr (Accumulate) {
      dst[j] ^= sum;
      dst[j + half] ^= right;
    } else {
      dst[j] = sum;
      dst[j + half] = right;
    }
  }
}
} // namespace ec_fft
