#pragma once
#include "field.hpp"

extern "C" void pcs_sha256_many(const uint8_t *, size_t, uint32_t, uint8_t *);

// A tile can be physically striped. Its first digest is always indexed in
// logical codeword order. Hash it while the completed rows are in cache.
inline void hash_rows(uint8_t *digests, size_t first, const E *tile, size_t count, size_t lanes) {
#ifdef ENCODING_ONLY
  assert(digests == nullptr);
  (void)first; (void)tile; (void)count; (void)lanes;
#else
  if (digests == nullptr) return;
  assert(lanes && lanes <= UINT32_MAX / sizeof(E));
  pcs_sha256_many(reinterpret_cast<const uint8_t *>(tile), count,
                          uint32_t(lanes * sizeof(E)), digests + 32 * first);
#endif
}
