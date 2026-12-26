#pragma once
#include "field.hpp"
inline void disjoint_xor(E *__restrict dst, const E *__restrict src, int n) {
  for (int i = 0; i < n; ++i)
    dst[i] ^= src[i];
}
