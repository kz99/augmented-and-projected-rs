#pragma once
#include "fft_domain.hpp"
#include "transpose_fft.hpp"
#include <span>
#include <memory>

namespace projection {
// All rounds borrow the public tap table from their Rust stage. No tap
// conversion is needed. The only derived tables belong to the FFT.
struct Projected {
  const int k, n, width, count, storage_strips;
  // One 64-bit coefficient, or x and y for x + alpha*y in the native basis.
  const std::span<const S> native_weights;
  const bool full_weights;
  ec_fft::Domain domain;
  std::vector<SmallScale> normalizers;

  Projected(int k, int n, int width, int strips, std::span<const S> weights)
      : k(k), n(n), width(width), count(width - 1), storage_strips(strips), native_weights(weights),
        full_weights(weights.size() == 2 * size_t(n) * count), domain(k, n) {
    domain.finish_setup(strips != 0);
    assert(weights.size() == size_t(n) * count * (full_weights ? 2 : 1));
    assert(2 <= width && width <= k);
    if (!strips)
      return; // Verification uses only canonical twiddles.
    assert((strips == 16 || strips == 64) && k >= strips && n >= strips * std::max(32, strips));
    normalizers.reserve(n);
    for (auto d : domain.orbit.den)
      normalizers.emplace_back(d);
  }
  E tap_scale(size_t row, int tap, int physical) const {
    const S scale = domain.orbit.den[physical];
    if (!tap)
      return arithmetic().extension.to_canonical(scale);
    const size_t index = row * count + tap - 1;
    // The FFT denominator is always in the subfield and scales both limbs.
    E value = full_weights
        ? E(prod(scale, native_weights[2 * index])) |
              (E(prod(scale, native_weights[2 * index + 1])) << 64)
        : E(prod(scale, native_weights[index]));
    return arithmetic().extension.to_canonical(value);
  }
  E canonical_weight(int row, int tap) const {
    if (!tap)
      return E(1);
    const size_t index = size_t(row) * count + tap - 1;
    E value = full_weights ? field_element(vld1q_u64(native_weights.data() + 2 * index))
                           : E(native_weights[index]);
    return arithmetic().extension.to_canonical(value);
  }
  E canonical_den(int phys) const { return arithmetic().extension.to_canonical(domain.orbit.den[phys]); }

  template <int G, int Strips> void upper_fft(const E *, E *, int, int) const;
  template <int Strips> size_t retained_position(size_t logical) const;
  template <int Strips, int taps> void encode_retained(const E *, E *, uint8_t *) const;
};
inline int projected_physical(const Projected &p, size_t row, int tap) {
  assert(row < size_t(p.n));
  const int natural = (int(row) + tap) & (p.n - 1);
  return reversed(natural, std::countr_zero(unsigned(p.n)));
}

inline E projected_scale(E coefficient, E value) {
  return ec_fft::scale_small(CanonicalScale(coefficient), value);
}

} // namespace projection
