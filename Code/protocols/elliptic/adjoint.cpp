#include "plan.hpp"

namespace aug {
Poly sum_cosets(const Poly &blocks, int dimension) {
  Poly coefficients(dimension);
  for (int start = 0; start < int(blocks.size()); start += dimension)
    disjoint_xor(coefficients.data(), blocks.data() + start, dimension);
  return coefficients;
}
// Window locations traverse the orbit in bit-reversed order. Combine
// consecutive source points, then write short consecutive destination runs.
static void scatter_windows(const Windows &w, const E *masks, const E *parity, E *target,
                            int period) {
  constexpr int side = 16;
  const int band = period / side;
  const int length = (w.count - 1) * w.spacing + w.width;
  for (int base = 0; base < length; base += period) {
    const int extent = std::min(period, length - base);
    const int strips = (extent + band - 1) / band;
    const int blocks = (std::min(band, extent) + side - 1) / side;
    pcs_workers::ranges(blocks, 4, [&](size_t a, size_t b) {
      for (int block = int(a); block < int(b); ++block) {
        E tile[side][side]{};
        for (int s = 0; s < strips; ++s) {
          const int first = base + s * band + block * side;
          const int active = std::min(side, base + extent - first);
          for (int z = 0; z < active; ++z) {
            const int point = first + z;
            const int left = std::max(0, (point - w.width + w.spacing) / w.spacing);
            const int right = std::min(w.count - 1, point / w.spacing);
            DotProduct dot{};
            for (int row = left; row <= right; ++row)
              dot.add(load_field(parity + row),
                      load_field(masks + size_t(row) * w.width + point - row * w.spacing));
            tile[z][reversed(s, 4)] = dot.value();
          }
        }
        for (int z = 0; z < std::min(side, extent - block * side); ++z) {
          E *dst = target + w.locations[base + block * side + z];
          disjoint_xor(dst, tile[z], side);
        }
      }
    });
  }
}
// Transpose two consecutive elliptic butterflies while the four entries are in registers.
static void transpose_pair(E *values, const ec_fft::EcTwiddles &tw, int start, int half,
                           int level) {
  const int block = start / (2 * half);
  const auto &l = tw[level][block], &r = tw[level][block + 1], &top = tw[level + 1][block / 2];
  for (int off = 0; off < half; ++off) {
    E *at = values + start + off;
    const auto a = load_field(at), b = load_field(at + half);
    const auto c = load_field(at + 2 * half), d = load_field(at + 3 * half);
    const auto ab = a ^ b, cd = c ^ d, high_l = b ^ l.apply(ab), high_r = d ^ r.apply(cd);
    const auto first = ab ^ cd, second = high_l ^ high_r;
    at[0] = field_element(first);
    at[half] = field_element(second);
    at[2 * half] = field_element(cd ^ top.apply(first));
    at[3 * half] = field_element(high_r ^ top.apply(second));
  }
}

static Poly transpose_main(Poly values, int k, const ec_fft::EcTwiddles &tw) {
  const int length = int(values.size());
  int tile = 1;
  while (tile <= k / 4 && tile < 4096)
    tile *= 4;
  const int local_levels = std::countr_zero(unsigned(tile));
  pcs_workers::jobs(size_t(length / tile), [&](size_t t) {
    const int start = int(t) * tile;
    for (int h = 1, level = 0; h < tile; h *= 4, level += 2)
      for (int i = start; i < start + tile; i += 4 * h)
        transpose_pair(values.data(), tw, i, h, level);
  });
  int half = tile, level = local_levels;
  for (; half <= k / 4; half *= 4, level += 2) {
    pcs_workers::ranges(length / (4 * half), 1, [&](size_t a, size_t b) {
      for (size_t i = a; i < b; ++i)
        transpose_pair(values.data(), tw, int(i) * 4 * half, half, level);
    });
  }
  if (half < k) {
    pcs_workers::ranges(length / (2 * half), 1, [&](size_t a, size_t b) {
      for (size_t block = a; block < b; ++block) {
        E *low = values.data() + block * 2 * half;
        const auto &scale = tw[level][block];

        ec_fft::transpose_block(low, low, half, half, scale);
      }
    });
  }
  return values;
}
Poly Plan::sampled_corrections(const size_t *indices, const E *scales, size_t count) const {
  std::vector<size_t> starts;
  for (size_t i = 0; i < count; ++i)
    if (!i || indices[i] / stride / h != indices[i - 1] / stride / h)
      starts.push_back(i);
  const int groups_count = starts.size();
  starts.push_back(count);
  const int parts = std::min(pcs_workers::limit(), std::max(1, groups_count));
  std::vector<Poly> sums(parts, Poly(h));
  pcs_workers::ranges(parts, 1, [&](size_t first, size_t end) {
    Poly scratch(h);
    std::vector<int> groups, next;
    for (int part = int(first); part < int(end); ++part)
      for (int g = part * groups_count / parts; g < (part + 1) * groups_count / parts; ++g) {
        size_t lo = starts[g];
        const int coset = int(indices[lo] / stride) / h;
        const int offset = coset * h;
        groups.clear();
        std::fill(scratch.begin(), scratch.end(), E{0});
        do {
          const int index = int(indices[lo] / stride) - offset;
          scratch[index] ^= scale_small(canonical_parity[indices[lo]], scales[lo]);
          const int first_pair = index & ~1;
          if (groups.empty() || groups.back() != first_pair)
            groups.push_back(first_pair);
          ++lo;
        } while (lo < starts[g + 1]);
        for (int half = 1, level = 0; half < h; half *= 2, ++level) {
          next.clear();
          for (int j : groups) {
            const auto &twiddle = domain.twiddles[skip + level][(offset + j) / (2 * half)];

            ec_fft::transpose_block(scratch.data() + j, scratch.data() + j, half, half, twiddle);
            const int parent = j & ~(4 * half - 1);
            if (next.empty() || next.back() != parent)
              next.push_back(parent);
          }
          groups.swap(next);
        }
        disjoint_xor(sums[part].data(), scratch.data(), h);
      }
  });
  Poly result = std::move(sums[0]);
  for (int part = 1; part < parts; ++part)
    disjoint_xor(result.data(), sums[part].data(), h);
  return result;
}
void Plan::weights(const size_t *indices, const E *scales, size_t count, E *output) const {
  Poly values(n);
  for (size_t i = 0; i < count; ++i)
    if (indices[i] != size_t(zero_message))
      values[indices[i]] ^= scales[i];
  Poly parity = sampled_corrections(indices, scales, count);

  const E *masks = canonical_masks.data();
  E *target = values.data();
  const int period = n;
  const int length = (window.count - 1) * window.spacing + window.width;
  if (period >= 4096 && length >= period / 8) {
    scatter_windows(window, masks, parity.data(), target, period);

  } else {
    // Within one traversal of the orbit every scatter address is distinct.
    for (int base = 0; base < length; base += period) {
      const int extent = std::min(period, length - base);
      pcs_workers::ranges(extent, 512, [&](size_t first, size_t last) {
        for (int point = base + int(first); point < base + int(last); ++point) {
          const int left = std::max(0, (point - window.width + window.spacing) / window.spacing);
          const int right = std::min(window.count - 1, point / window.spacing);
          DotProduct dot{};
          for (int row = left; row <= right; ++row)
            dot.add(load_field(parity.data() + row),
                    load_field(masks + size_t(row) * window.width + point - row * window.spacing));
          target[window.locations[point]] ^= dot.value();
        }
      });
    }
  }
  Poly result = sum_cosets(transpose_main(std::move(values), k, domain.twiddles), k);
  std::copy_n(result.data(), k, output);
}

} // namespace aug

extern "C" void elliptic_encoder_weights(const aug::Plan *p, const size_t *indices, const E *scales,
                                    size_t count, E *out) {
  p->weights(indices, scales, count, out);
}
