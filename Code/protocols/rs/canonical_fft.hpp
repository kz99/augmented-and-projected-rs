#pragma once
#include "canonical_scale.hpp"
#include "workers.hpp"

class CanonicalFFT {
  static constexpr unsigned split = 12;
  static constexpr unsigned chunk = 1 << split;
  std::vector<CanonicalScale> low_twiddles, high_twiddles;

  static inline uint64x2_t load(const E *value) {
    return vreinterpretq_u64_u8(
        vld1q_u8(reinterpret_cast<const uint8_t *>(value)));
  }

  static inline void store(E *value, uint64x2_t lanes) {
    vst1q_u8(reinterpret_cast<uint8_t *>(value), vreinterpretq_u8_u64(lanes));
  }

  template <int FixedHalf = 0>
  void stage(E *out, int start, int finish, int half, size_t rows) const {
    if constexpr (FixedHalf)
      half = FixedHalf;
    const size_t half_symbols = size_t(half) * rows;
    for (int off = start; off < finish; off += 2 * half) {
      const int block = off / (2 * half);
      E *buffer = out + size_t(off) * rows;
      if (block == 0) {
        disjoint_xor(buffer + half_symbols, buffer, int(half_symbols));
        continue;
      }
      const auto multiplier = twiddle(block);
      for (size_t j = 0; j < half_symbols; ++j) {
        E *left = buffer + j;
        E *right = left + half_symbols;
        const auto high = load(right);
        const auto low = veorq_u64(load(left), multiplier.apply(high));
        store(left, low);
        store(right, veorq_u64(high, low));
      }
    }
  }

  // Consume two stages while the four values are in registers.
  template <int FixedHalf = 0, bool FromMessage = false>
  void stage_pair(E *out, int start, int finish, int half, size_t rows,
                  const E *message = nullptr, size_t lo = 0, size_t hi = SIZE_MAX) const {
    if constexpr (FixedHalf)
      half = FixedHalf;
    const size_t quarter_symbols = size_t(half / 2) * rows;
    for (int off = start; off < finish; off += 2 * half) {
      const int block = off / (2 * half);
      E *a = out + size_t(off) * rows;
      E *b = a + quarter_symbols;
      E *c = b + quarter_symbols;
      E *d = c + quarter_symbols;
      const E *sa = FromMessage ? message + size_t(off - start) * rows : a;
      const E *sb = sa + quarter_symbols;
      const E *sc = sb + quarter_symbols;
      const E *sd = sc + quarter_symbols;
      const auto &top = twiddle(block);
      const auto &left = twiddle(2 * block);
      const auto &right = twiddle(2 * block + 1);
      if (block == 0) {
        for (size_t j = lo; j < std::min(hi, quarter_symbols); ++j) {
          const auto aa = load(sa + j), bb = load(sb + j);
          const auto dd = veorq_u64(load(sd + j), bb);
          const auto cc = veorq_u64(veorq_u64(load(sc + j), aa), right.apply(dd));
          if constexpr (FromMessage)
            store(a + j, aa);
          store(b + j, veorq_u64(aa, bb));
          store(c + j, cc);
          store(d + j, veorq_u64(cc, dd));
        }
        continue;
      }
      for (size_t j = lo; j < std::min(hi, quarter_symbols); ++j) {
        const auto c0 = load(sc + j), d0 = load(sd + j);
        const auto a0 = load(sa + j);
        // The top product on c0 contributes to both final outputs.
        // Keep it unreduced until adding the last-stage product.
        const auto common = top.unreduced(c0);
        const auto b1 = veorq_u64(load(sb + j), top.apply(d0));
        const auto d1 = veorq_u64(d0, b1);
        const auto cc = veorq_u64(veorq_u64(c0, a0),
                                  CanonicalScale::reduce_sum(common, right.unreduced(d1)));
        const auto aa = veorq_u64(a0, CanonicalScale::reduce_sum(common, left.unreduced(b1)));
        store(a + j, aa);
        store(b + j, veorq_u64(aa, b1));
        store(c + j, cc);
        store(d + j, veorq_u64(cc, d1));
      }
    }
  }

  // A node needs only the children that contain queried indices.
  void evaluate_node(E *coeffs, size_t base, size_t size,
                     const size_t *indices, size_t count, E *out) const {
    if (size == 1) {
      std::fill_n(out, count, *coeffs);
      return;
    }
    const size_t half = size / 2;
    const size_t left = std::lower_bound(indices, indices + count, base + half) - indices;
    const auto &scale = twiddle(base / size);
    for (size_t i = 0; i < half; ++i) {
      const auto high = load(coeffs + half + i);
      const auto value = veorq_u64(load(coeffs + i), scale.apply(high));
      if (left)
        store(coeffs + i, value);
      if (left < count)
        store(coeffs + half + i, veorq_u64(value, high));
    }
    if (left)
      evaluate_node(coeffs, base, half, indices, left, out);
    if (left < count)
      evaluate_node(coeffs + half, base + half, half, indices + left, count - left, out + left);
  }

  void transpose_node(E *buffer, size_t base, size_t length,
                      const size_t *indices, size_t count) const {
    if (length == 1)
      return;
    const size_t half = length / 2;
    const size_t left = std::lower_bound(indices, indices + count, base + half) - indices;
    if (left)
      transpose_node(buffer, base, half, indices, left);
    if (left < count)
      transpose_node(buffer + half, base + half, half, indices + left, count - left);
    const auto &scale = twiddle(base / length);
    for (size_t i = 0; i < half; ++i) {
      const auto upper = load(buffer + half + i);
      const auto sum = veorq_u64(load(buffer + i), upper);
      store(buffer + i, sum);
      store(buffer + half + i, veorq_u64(upper, scale.apply(sum)));
    }
  }

  template <int Half>
  void finish_tile(E *out, int start, int end, size_t rows) const {
    if constexpr (Half == 1) {
      stage<1>(out, start, end, 1, rows);
    } else {
      stage_pair<Half>(out, start, end, Half, rows);
      if constexpr (Half > 2)
        finish_tile<Half / 4>(out, start, end, rows);
    }
  }

  template <int Tile, class Finish>
  void finish_region(E *output, int start, int length, size_t rows,
                     const Finish &finish) const {
    if (length == Tile) {
      finish_tile<Tile / 2>(output, start, start + length, rows);
      finish(start, length);
      return;
    }
    if (length == 2 * Tile) {
      stage<Tile>(output, start, start + length, Tile, rows);
      finish_region<Tile>(output, start, Tile, rows, finish);
      finish_region<Tile>(output, start + Tile, Tile, rows, finish);
      return;
    }
    stage_pair(output, start, start + length, length / 2, rows);
    const int quarter = length / 4;
    for (int off = start; off < start + length; off += quarter)
      finish_region<Tile>(output, off, quarter, rows, finish);
  }

  // Process two levels of every coset, working on the same interval of
  // each output quarter. A job writes at most 256 KiB in total.
  template <bool FromMessage>
  void split_levels(E *output, const E *input, int length, int n, size_t rows) const {
    constexpr size_t slice = 4096;
    const size_t symbols = size_t(length / 4) * rows;
    const size_t slices = (symbols + slice - 1) / slice;
    pcs_workers::jobs((n / length) * slices, [&](size_t job) {
      const int start = int(job / slices) * length;
      const size_t lo = job % slices * slice;
      stage_pair<0, FromMessage>(output, start, start + length, length / 2, rows,
                                 input, lo, lo + slice);
    });
  }

public:
  template <class Basis>
  explicit CanonicalFFT(const Basis &basis) {
    const unsigned length = 1 << (basis.size() - 1);
    const auto make_scales = [&](unsigned size, unsigned offset) {
      Poly values(size);
      std::vector<CanonicalScale> table;
      table.reserve(size);
      for (unsigned i = 0; i < size; ++i) {
        if (i)
          values[i] = values[i & (i - 1)] ^ basis[1 + offset + std::countr_zero(i)];
        table.emplace_back(values[i]);
      }
      return table;
    };
    low_twiddles = make_scales(std::min(length, chunk), 0);
    high_twiddles = make_scales(std::max(1u, length / chunk), split);
  }

  CanonicalScale twiddle(size_t block) const {
    auto result = low_twiddles[block & (chunk - 1)];
    const auto &high = high_twiddles[block >> split];
    result.low = veorq_u64(result.low, high.low);
    result.high = veorq_u64(result.high, high.high);
    return result;
  }

  // Each coset transposes independently. Subtrees with no query start
  // at zero and need no butterfly until they join a nonzero subtree.
  void transpose_queries(size_t k, const size_t *indices, const E *scales,
                         size_t count, E *output) const {
    if (count == 0) {
      std::fill_n(output, k, E(0));
      return;
    }
    std::vector<size_t> starts{0};
    for (size_t i = 1; i < count; ++i)
      if (indices[i] / k != indices[i - 1] / k)
        starts.push_back(i);
    const size_t groups = starts.size();
    starts.push_back(count);
    const size_t parts = k < 8192 ? 1 : std::min<size_t>(pcs_workers::limit(), groups);

    // Each part writes the first coset directly, then accumulates the rest.
    // The first part can use the caller's buffer as its accumulator.
    std::vector<Poly> extra(parts - 1);
    pcs_workers::ranges(parts, 1, [&](size_t begin, size_t end) {
      Poly scratch;
      for (size_t part = begin; part < end; ++part) {
        if (part)
          extra[part - 1].resize(k);
        E *sum = part ? extra[part - 1].data() : output;
        const size_t first = groups * part / parts;
        for (size_t g = first; g < groups * (part + 1) / parts; ++g) {
          if (g != first)
            scratch.resize(k);
          E *buffer = g == first ? sum : scratch.data();
          std::fill_n(buffer, k, E(0));
          const size_t lo = starts[g], hi = starts[g + 1], base = indices[lo] / k * k;
          for (size_t i = lo; i < hi; ++i)
            buffer[indices[i] - base] = scales[i];
          transpose_node(buffer, base, k, indices + lo, hi - lo);
          if (buffer != sum)
            disjoint_xor(sum, buffer, k);
        }
      }
    });
    if (!extra.empty())
      pcs_workers::ranges(k, 4096, [&](size_t lo, size_t hi) {
        for (const auto &sum : extra)
          disjoint_xor(output + lo, sum.data() + lo, hi - lo);
      });
  }

  void evaluate(const E *message, size_t k, const size_t *indices,
                size_t count, E *values) const {
    auto scratch = std::make_unique_for_overwrite<E[]>(k);
    for (size_t first = 0; first < count;) {
      const size_t base = indices[first] / k * k;
      const size_t end = std::lower_bound(indices + first, indices + count, base + k) - indices;
      std::copy_n(message, k, scratch.get());
      evaluate_node(scratch.get(), base, k, indices + first, end - first, values + first);
      first = end;
    }
  }

  template <class Finish>
  void encode_and_visit(const E *input, E *output, int k, int n, size_t rows,
                        const Finish &finish) const {
    constexpr int tile = 256;
    assert(k >= tile && std::has_single_bit(unsigned(k)));
    if (k >= 4096 && pcs_workers::limit() == 8) {
      split_levels<true>(output, input, k, n, rows);
      int subtree = k / 4;
      if (pcs_workers::settings.split_rs) {
        split_levels<false>(output, nullptr, subtree, n, rows);
        subtree /= 4;
      }
      pcs_workers::jobs(n / subtree, [&](size_t job) {
        finish_region<tile>(output, int(job) * subtree, subtree, rows, finish);
      });
      return;
    }

    pcs_workers::ranges(n / k, 1, [&](size_t first, size_t end) {
      for (size_t job = first; job < end; ++job) {
        const int start = int(job) * k;
        if (k < 4 * tile) {
          std::copy_n(input, size_t(k) * rows, output + size_t(start) * rows);
          finish_region<tile>(output, start, k, rows, finish);
          continue;
        }
        stage_pair<0, true>(output, start, start + k, k / 2, rows, input);
        for (int offset = start; offset < start + k; offset += k / 4)
          finish_region<tile>(output, offset, k / 4, rows, finish);
      }
    });
  }
};
