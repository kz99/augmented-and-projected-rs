#include "row_hash.hpp"
#include "workers.hpp"
#include "arithmetic.hpp"
#include "canonical_fft.hpp"

#include <array>
#include <memory>

namespace {
// Only the ordinary additive transform is used in the Johnson baseline.
struct Additive {
  int k, n;
  Poly cantor_basis;
  CanonicalFFT fft;
  Additive(int dimension, int length)
      : k(dimension), n(length), cantor_basis(basis(n)), fft(cantor_basis) {}

  // The first sixteen Cantor vectors use the fixed GF(2^16) basis of the
  // v1 domain. Embed them via xi, then extend the chain in GF(2^64).
  static uint16_t square16(uint16_t a) {
    unsigned value = unsigned(carryless(a, a));
    for (int i = 30; i >= 16; --i)
      if ((value >> i) & 1)
        value ^= 0x138cbu << (i - 16);
    return uint16_t(value);
  }

  static Poly basis(int n) {
    const auto &a = arithmetic();
    const int length = std::countr_zero(unsigned(n));
    Poly result(length);
    unsigned element = 1;
    for (int i = 0; i < std::min(16, length); ++i) {
      if (i) {
        unsigned x = 1;
        while (x < 65536 && (square16(x) ^ x) != element)
          ++x;
        assert(x < 65536);
        element = x;
      }
      for (int bit = 15; bit >= 0; --bit)
        result[i] = mul(result[i], a.field.xi) ^ ((element >> bit) & 1);
    }
    for (int i = 16; i < length; ++i) {
      const uint64_t previous = a.extension.from_canonical(result[i - 1]);
      result[i] = a.extension.to_canonical(preimage(previous));
    }
    return result;
  }

  // Solve x^2 + x = target in the native 64-bit subfield.
  static uint64_t preimage(uint64_t target) {
    std::array<uint64_t, 64> left{}, right{};
    for (int i = 0; i < 64; ++i) {
      uint64_t x = uint64_t(1) << i, y = NativeExtension::jmul(x, x) ^ x;
      while (y) {
        int b = 63 - std::countl_zero(y);
        if (!left[b]) {
          left[b] = y;
          right[b] = x;
          break;
        }
        y ^= left[b];
        x ^= right[b];
      }
    }
    uint64_t result = 0;
    while (target) {
      int b = 63 - std::countl_zero(target);
      assert(left[b]);
      target ^= left[b];
      result ^= right[b];
    }
    return result;
  }

  E point(size_t index) const {
    E value = 0;
    for (; index; index &= index - 1)
      value ^= cantor_basis[std::countr_zero(index)];
    return value;
  }
};
} // namespace
extern "C" {
void *rs_fft_plan(int k, int n) { return new Additive(k, n); }
void rs_encoder_drop(void *encoder) { delete static_cast<Additive *>(encoder); }
void rs_encoder_weights(const void *encoder, const size_t *indices, const E *scales, size_t count,
                         E *out) {
  const auto &rs = *static_cast<const Additive *>(encoder);
  rs.fft.transpose_queries(rs.k, indices, scales, count, out);
}
void rs_encoder_evaluate(void *encoder, const E *input, const size_t *indices, size_t count,
                          E *out) {
  const auto &rs = *static_cast<const Additive *>(encoder);
  rs.fft.evaluate(input, rs.k, indices, count, out);
}
void rs_encode_rows(const void *encoder, const E *input, E *output, size_t rows,
                        uint8_t *digests) {
  const auto &plan = *static_cast<const Additive *>(encoder);
  assert(rows > 0 && rows <= (UINT32_MAX / sizeof(E)));
  plan.fft.encode_and_visit(input, output, plan.k, plan.n, rows, [&](int start, int count) {
    // Hash completed blocks while their field elements are still cached.
    hash_rows(digests, start, output + size_t(start) * rows, count, rows);
  });
}

void rs_encode_one(const void *plan, const E *message, E *out) {
  rs_encode_rows(plan, message, out, 1, nullptr);
}

void rs_lifted(const void *encoder, const E *terminal, size_t terminal_len, const E *point,
                size_t folded, const size_t *indices, size_t count, E *out) {
  const auto &plan = *static_cast<const Additive *>(encoder);
  assert((terminal_len << folded) == size_t(plan.k));
  if (!count)
    return;
  std::vector<size_t> projected(count);
  for (size_t i = 0; i < count; ++i)
    projected[i] = indices[i] >> folded;
  plan.fft.evaluate(terminal, terminal_len, projected.data(), count, out);
  for (size_t i = 0; i < count; ++i) {
    E factor = 1;
    for (size_t j = 0; j < folded; ++j) {
      const E coordinate = point[folded - 1 - j];
      const E subspace = plan.point(indices[i] >> j);
      factor = mul(factor, 1 ^ mul(coordinate, 1 ^ subspace));
    }
    out[i] = mul(out[i], factor);
  }
}
}
