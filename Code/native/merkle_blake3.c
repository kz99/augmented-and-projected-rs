#include "blake3_impl.h"

#if defined(__aarch64__) && BLAKE3_USE_NEON == 1
// Specialize the bundled four-message permutation for fixed-length Merkle
// rows. Each row is a complete single-chunk BLAKE3 message.
// Compiling the NEON implementation in this translation unit lets Clang
// specialize the chunk flags, counters and block counts for these calls.
__attribute__((always_inline)) void blake3_hash4_neon(
    const uint8_t *const *inputs, size_t blocks, const uint32_t key[8],
    uint64_t counter, bool increment_counter, uint8_t flags,
    uint8_t flags_start, uint8_t flags_end, uint8_t *out);
#include "blake3_neon.c"

static __attribute__((always_inline)) inline void
whir_hash_four_at_a_time(const uint8_t *rows, uint8_t *out, size_t groups, size_t blocks) {
  const size_t stride = blocks * BLAKE3_BLOCK_LEN;
  for (size_t g = 0; g < groups; ++g) {
    const uint8_t *row[4] = { rows, rows + stride, rows + 2 * stride, rows + 3 * stride };
    blake3_hash4_neon(row, blocks, IV, 0, false, 0, CHUNK_START, CHUNK_END | ROOT, out);
    rows += 4 * stride;
    out += 4 * BLAKE3_OUT_LEN;
  }
}

static bool whir_hash_full_groups(const uint8_t *rows, size_t count, size_t len, uint8_t *out) {
  if (count < 4) return false;
  switch (len) {
    case 64: whir_hash_four_at_a_time(rows, out, count / 4, 1); break;
    case 128: whir_hash_four_at_a_time(rows, out, count / 4, 2); break;
    case 256: whir_hash_four_at_a_time(rows, out, count / 4, 4); break;
    case 512: whir_hash_four_at_a_time(rows, out, count / 4, 8); break;
    case 1024: whir_hash_four_at_a_time(rows, out, count / 4, 16); break;
    default: return false;
  }
  return true;
}
#endif

void pcs_blake3_one(const uint8_t *input, size_t len, uint8_t *out) {
  blake3_hasher hasher;
  blake3_hasher_init(&hasher);
  blake3_hasher_update(&hasher, input, len);
  blake3_hasher_finalize(&hasher, out, BLAKE3_OUT_LEN);
}

void pcs_blake3_many_serial(const uint8_t *input, size_t count, size_t len,
                            uint8_t *out) {
  if (len == 0 || len > BLAKE3_CHUNK_LEN || len % BLAKE3_BLOCK_LEN != 0) {
    for (size_t i = 0; i < count; ++i) {
      pcs_blake3_one(input + i * len, len, out + i * BLAKE3_OUT_LEN);
    }
    return;
  }

#if defined(__aarch64__) && BLAKE3_USE_NEON == 1
  if (whir_hash_full_groups(input, count, len, out)) {
    for (size_t i = count - count % 4; i < count; ++i)
      pcs_blake3_one(input + i * len, len, out + i * BLAKE3_OUT_LEN);
    return;
  }
#endif
  const uint8_t *messages[32];
  for (size_t offset = 0; offset < count; offset += 32) {
    const size_t batch = count - offset < 32 ? count - offset : 32;
    for (size_t i = 0; i < batch; ++i) {
      messages[i] = input + (offset + i) * len;
    }
    // Each input is one chunk, so the root flag belongs on its last block.
    // The first 32 bytes of the root output are the first eight compression words.
    blake3_hash_many(messages, batch, len / BLAKE3_BLOCK_LEN, IV, 0, false,
                     0, CHUNK_START, CHUNK_END | ROOT,
                     out + offset * BLAKE3_OUT_LEN);
  }
}
