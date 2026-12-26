#pragma once
#include "elliptic_orbit.hpp"
#include "arithmetic.hpp"
#include "canonical_scale.hpp"
#include <limits>

// An orbit is indexed in logical order. The FFT sees contiguous groups of
// interleaved rows. "skip" selects the first twiddle level, and "start"
// selects the coset. Twiddles may be native SmallScale or CanonicalScale.
namespace ec_fft {
inline E scale_small(const SmallScale &scale, E value) {
  return field_element(vreinterpretq_u64_u8(
      scale.apply(vreinterpretq_u8_u64(field_lanes(value)))));
}

inline E scale_small(const CanonicalScale &scale, E value) {
  return field_element(scale.apply(field_lanes(value)));
}
inline void elliptic_fft(const Orbit &orbit, int skip, const Poly &coefficients,
                         Poly &output) {
  const int k = coefficients.size(), n = output.size();
  for (int start = 0; start < n; start += k)
    std::copy(coefficients.begin(), coefficients.end(), output.begin() + start);
  for (int half = k / 2; half > 0; half /= 2)
    for (int start = 0; start < n; start += 2 * half) {
      const auto &scale = orbit.twiddle(skip + std::countr_zero(unsigned(half)),
                                       start / (2 * half));
      for (int i = start; i < start + half; ++i) {
        const E hi = output[i + half];
        output[i] ^= scale_small(scale, hi);
        output[i + half] = output[i] ^ hi;
      }
    }
}

using EcTwiddles = std::vector<std::vector<CanonicalScale>>;
inline int data_tile() { return int(pcs_workers::settings.fft_tile); }
inline EcTwiddles prepare_twiddles(const Orbit &source) {
  const auto &map = arithmetic().extension.to_canonical;
  EcTwiddles result(source.tw.size());
  for (size_t level = 0; level < result.size(); ++level) {
    result[level].reserve(source.tw[level].size());
    for (const auto &twiddle : source.tw[level])
      result[level].emplace_back(map(twiddle.scalar));
  }
  return result;
}

inline uint64x2_t multiply(const SmallScale &by, uint64x2_t value) {
  return vreinterpretq_u64_u8(by.apply(vreinterpretq_u8_u64(value)));
}
inline uint64x2_t multiply(const CanonicalScale &by, uint64x2_t value) {
  return by.apply(value);
}
template <int Rows, class Twiddles>
inline void radix_pair(const Twiddles &twiddles, int skip, const E *from,
                       E *out, int start, int length, int half, int rows,
                       int lane_start = 0, int lane_end = std::numeric_limits<int>::max()) {
  rows = Rows ? Rows : rows;
  const int level = skip + std::countr_zero(unsigned(half));
  for (int off = 0; off < length; off += 2 * half) {
    const int block = (start + off) / (2 * half);
    const auto &top = twiddles[level][block];
    E *a = out + size_t(off) * rows;
    const E *sa = from + size_t(off) * rows;
    if (half == 1) {
      E *b = a + rows;
      const E *sb = sa + rows;
      for (int i = 0; i < rows; ++i) {
        auto hi = load_field(sb + i);
        auto lo = veorq_u64(load_field(sa + i), multiply(top, hi));
        vst1q_u64(reinterpret_cast<uint64_t *>(a + i), lo);
        vst1q_u64(reinterpret_cast<uint64_t *>(b + i), veorq_u64(lo, hi));
      }
      continue;
    }
    const int quarter = (half / 2) * rows;
    E *b = a + quarter, *c = b + quarter, *d = c + quarter;
    const E *sb = sa + quarter, *sc = sb + quarter, *sd = sc + quarter;
    const auto &left = twiddles[level - 1][2 * block];
    const auto &right = twiddles[level - 1][2 * block + 1];
    for (int i = lane_start; i < std::min(lane_end, quarter); ++i) {
      const auto c0 = load_field(sc + i), d0 = load_field(sd + i);
      const auto a0 = veorq_u64(load_field(sa + i), multiply(top, c0));
      const auto b1 = veorq_u64(load_field(sb + i), multiply(top, d0));
      const auto d1 = veorq_u64(d0, b1);
      const auto cc = veorq_u64(veorq_u64(c0, a0), multiply(right, d1));
      const auto aa = veorq_u64(a0, multiply(left, b1));
      vst1q_u64(reinterpret_cast<uint64_t *>(a + i), aa);
      vst1q_u64(reinterpret_cast<uint64_t *>(b + i), veorq_u64(aa, b1));
      vst1q_u64(reinterpret_cast<uint64_t *>(c + i), cc);
      vst1q_u64(reinterpret_cast<uint64_t *>(d + i), veorq_u64(cc, d1));
    }
  }
}

// Complete the largest butterfly pairs before processing smaller,
// independent regions of the output.
template <int Rows, int Stop = 1, class Twiddles>
inline void transform_coset(const Twiddles &twiddles, int skip,
                            const E *input, E *out,
                            int coefficients, int start, int rows) {
  rows = Rows ? Rows : rows;
  // Stop at a partial transform for striped projection. The projection
  // kernel finishes these small subtrees directly in its leaf buffers.
  if (coefficients == Stop) {
    if (input != out) std::copy_n(input, size_t(rows) * Stop, out);
    return;
  }
  static_assert(Stop >= 1 && std::has_single_bit(unsigned(Stop)));
  assert(std::has_single_bit(unsigned(coefficients)) && coefficients >= Stop);
  const int tile = Stop > 1 ? std::max(Stop, 8192 / rows)
                            : (data_tile() > 0 ? std::max(4, data_tile() / rows) : coefficients);
  int region = coefficients, half = coefficients / 2;
  const E *source = input;
  while (region > tile) {
    radix_pair<Rows>(twiddles, skip, source, out, start, coefficients, half, rows);
    source = out;
    half /= 4;
    region /= 4;
  }
  for (int off = 0; off < coefficients; off += region) {
    const E *from = source + size_t(off) * rows;
    E *dest = out + size_t(off) * rows;
    int current = half;
    for (; current >= (Stop == 1 ? 1 : 2 * Stop); current /= 4) {
      radix_pair<Rows>(twiddles, skip, from, dest, start + off, region, current, rows);
      from = dest;
    }
    if constexpr (Stop > 1) {
      // A partial transform can have one unpaired level. Group the remaining
      // Stop rows as lanes to reuse the last single butterfly of radix_pair.
      if (current == Stop)
        radix_pair<Rows * Stop>(twiddles, skip + std::countr_zero(unsigned(Stop)), from, dest,
                                (start + off) / Stop, region / Stop, 1, rows * Stop);
    }
  }
}

template <int Rows>
inline void transform_head(const EcTwiddles &twiddles, int skip, const E *input, E *out,
                           int k, int rows, int cosets) {
  const int width = (k / 4) * rows;
  constexpr int tile = 4096;
  const int tiles = (width + tile - 1) / tile;
  pcs_workers::ranges(cosets * tiles, 1, [&](size_t first, size_t end) {
    for (int task = int(first); task < int(end); ++task) {
      const int lane = (task % tiles) * tile, start = (task / tiles) * k;
      radix_pair<Rows>(twiddles, skip, input, out + size_t(start) * rows,
                       start, k, k / 2, rows, lane, lane + tile);
    }
  });
}

template <int Rows>
inline void depth_first(const EcTwiddles &tw, int skip, const E *src, E *out,
                        int len, int start, int rows) {
  if (size_t(len) * rows <= 16384 || len < 4) {
    transform_coset<Rows>(tw, skip, src, out, len, start, rows);
    return;
  }
  radix_pair<Rows>(tw, skip, src, out, start, len, len / 2, rows);
  const int quarter = len / 4;
  for (int j = 0; j < 4; ++j) {
    E *child = out + size_t(j) * quarter * rows;
    depth_first<Rows>(tw, skip, child, child, quarter, start + j * quarter, rows);
  }
}
} // namespace ec_fft
