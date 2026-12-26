#include "workers.hpp"
#include <CommonCrypto/CommonDigest.h>
#include <arm_neon.h>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace {
constexpr uint32_t initial[8] = {
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
};
constexpr uint32_t constants[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};

constexpr size_t block_size = 64;
constexpr size_t digest_size = 32;
using Words = uint32x4_t;

inline Words load_big_endian(const uint8_t *bytes) {
  return vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(bytes)));
}

inline void store_big_endian(uint8_t *bytes, Words words) {
  vst1q_u8(bytes, vrev32q_u8(vreinterpretq_u8_u32(words)));
}

inline void four_rounds(Words &first, Words &second, Words schedule) {
  const auto old_first = first;
  first = vsha256hq_u32(first, second, schedule);
  second = vsha256h2q_u32(second, old_first, schedule);
}

// A whole-block SHA-256 message has its padding in a separate block.
// Its schedule depends only on the row width, so compute it at compile time.
template <size_t Blocks> consteval std::array<uint32_t, 64> padding_schedule() {
  std::array<uint32_t, 64> words{};
  words[0] = 0x80000000;
  words[15] = Blocks * block_size * 8;
  for (size_t i = 16; i < words.size(); ++i) {
    const auto low = words[i - 15];
    const auto high = words[i - 2];
    const auto sigma0 = std::rotr(low, 7) ^ std::rotr(low, 18) ^ (low >> 3);
    const auto sigma1 = std::rotr(high, 17) ^ std::rotr(high, 19) ^ (high >> 10);
    words[i] = words[i - 16] + sigma0 + words[i - 7] + sigma1;
  }
  for (size_t i = 0; i < words.size(); ++i)
    words[i] += constants[i];
  return words;
}

// Keep independent SHA-256 states in flight.
#ifdef PCS_RS
constexpr size_t lanes = 3;
#else
constexpr size_t lanes = 2;
#endif
template <size_t Round>
inline void compress_group(Words (&first)[lanes], Words (&second)[lanes],
                           Words (&message)[lanes][4]) {
  constexpr size_t slot = Round % 4;
  const auto k = vld1q_u32(constants + 4 * Round);
  for (size_t lane = 0; lane < lanes; ++lane) {
    auto &w = message[lane];
    four_rounds(first[lane], second[lane], vaddq_u32(w[slot], k));
    if constexpr (Round < 12) {
      const auto sigma0 = vsha256su0q_u32(w[slot], w[(slot + 1) % 4]);
      w[slot] = vsha256su1q_u32(sigma0, w[(slot + 2) % 4], w[(slot + 3) % 4]);
    }
  }
  if constexpr (Round < 15)
    compress_group<Round + 1>(first, second, message);
}

template <size_t Blocks> void hash_groups(const uint8_t *input, uint8_t *output, size_t pairs) {
  constexpr size_t len = Blocks * block_size;
  static constexpr auto pad = padding_schedule<Blocks>();
  for (size_t pair = 0; pair < pairs; ++pair) {
    const auto iv0 = vld1q_u32(initial);
    const auto iv1 = vld1q_u32(initial + 4);
    Words hash0[lanes], hash1[lanes];
    std::fill_n(hash0, lanes, iv0);
    std::fill_n(hash1, lanes, iv1);
    for (size_t block = 0; block < Blocks; ++block) {
      Words message[lanes][4];
      for (size_t lane = 0; lane < lanes; ++lane) {
        const auto *bytes = input + lane * len + block * block_size;
        for (size_t word = 0; word < 4; ++word)
          message[lane][word] = load_big_endian(bytes + 16 * word);
      }
      Words first[lanes], second[lanes];
      std::copy_n(hash0, lanes, first);
      std::copy_n(hash1, lanes, second);
      compress_group<0>(first, second, message);
      for (size_t lane = 0; lane < lanes; ++lane) {
        hash0[lane] = vaddq_u32(hash0[lane], first[lane]);
        hash1[lane] = vaddq_u32(hash1[lane], second[lane]);
      }
    }

    Words first[lanes], second[lanes];
    std::copy_n(hash0, lanes, first);
    std::copy_n(hash1, lanes, second);
#pragma clang loop unroll(full)
    for (size_t round = 0; round < 16; ++round) {
      const auto schedule = vld1q_u32(pad.data() + 4 * round);
      for (size_t lane = 0; lane < lanes; ++lane)
        four_rounds(first[lane], second[lane], schedule);
    }
    for (size_t lane = 0; lane < lanes; ++lane) {
      store_big_endian(output + lane * digest_size, vaddq_u32(hash0[lane], first[lane]));
      store_big_endian(output + lane * digest_size + 16, vaddq_u32(hash1[lane], second[lane]));
    }
    input += lanes * len;
    output += lanes * digest_size;
  }
}
} // namespace

extern "C" void pcs_sha256_one(const uint8_t *input, uint32_t len, uint8_t *output) {
  const uint8_t empty = 0;
  CC_SHA256(len == 0 ? &empty : input, len, output);
}

static void sha_many_serial(const uint8_t *input, size_t count, uint32_t len, uint8_t *output) {
  const size_t pairs = count / lanes;
  size_t hashed = pairs * lanes;
  switch (len) {
  case 128:
    hash_groups<2>(input, output, pairs);
    break;
  case 256:
    hash_groups<4>(input, output, pairs);
    break;
  case 512:
    hash_groups<8>(input, output, pairs);
    break;
  case 1024:
    hash_groups<16>(input, output, pairs);
    break;
  default:
    hashed = 0;
    break;
  }
  for (size_t i = hashed; i < count; ++i)
    pcs_sha256_one(input + i * len, len, output + i * digest_size);
}

extern "C" void pcs_sha256_many(const uint8_t *input, size_t count, uint32_t len, uint8_t *output) {
  pcs_workers::ranges(count, std::max<size_t>(32, 32768 / std::max<uint32_t>(1, len)),
                      [&](size_t first, size_t end) {
                        sha_many_serial(input + first * len, end - first, len, output + first * 32);
                      });
}

extern "C" void pcs_blake3_many_serial(const uint8_t *, size_t, size_t, uint8_t *);
#ifdef PCS_RS
extern "C" void pcs_build_tree(uint8_t *const *level, size_t n) {
  const auto target = pcs_workers::settings.tree_block;
  const size_t split = target >= 64 ? std::bit_floor(size_t(target)) : 1024;
  const size_t span = std::min(split, n);
  pcs_workers::jobs(n / span, [&](size_t job) {
    size_t start = job * span;
    int level_index = 0;
    for (size_t len = span; len > 16; len /= 2, ++level_index, start /= 2) {
      pcs_blake3_many_serial(level[level_index] + start * 32, len / 2, 64,
                             level[level_index + 1] + start * 16);
    }
  });
  int l = std::max(0, std::countr_zero(span) - 4);
  for (size_t len = n >> l; len > 1; len /= 2, ++l)
    pcs_workers::ranges(len / 2, 1024, [&](size_t a, size_t b) {
      pcs_blake3_many_serial(level[l] + a * 64, b - a, 64, level[l + 1] + a * 32);
    });
}
#endif
extern "C" void pcs_blake3_many(const uint8_t *msg, size_t count, size_t len, uint8_t *out) {
#ifdef PCS_ELLIPTIC
  constexpr size_t grain = 384;
#else
  constexpr size_t grain = 2048;
#endif
  pcs_workers::ranges(count, grain, [&](size_t begin, size_t end) {
    pcs_blake3_many_serial(msg + begin * len, end - begin, len, out + begin * 32);
  });
}
