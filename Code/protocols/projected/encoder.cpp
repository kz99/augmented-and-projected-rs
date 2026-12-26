#include "plan.hpp"
#include "row_hash.hpp"

namespace projection {
// Leave a small FFT subtree at each bit-reversed orbit index. Its leaves feed
// several projection windows while the field elements are still in cache.
template <int G, int Strips>
void Projected::upper_fft(const E *input, E *out, int offset, int size) const {
  if (size == Strips) {
    if (input != out)
      std::copy_n(input, size_t(size) * G, out);
    return;
  }
  if (count == 24 && size >= (1 << 16) / G && size >= 4 * Strips) {
    ec_fft::radix_pair<G>(domain.orbit.tw, 0, input, out, offset, size, size / 2, G);
    for (int child = 0; child < 4; ++child) {
      int jump = child * (size / 4);
      E *dst = out + size_t(jump) * G;
      upper_fft<G, Strips>(dst, dst, offset + jump, size / 4);
    }
    return;
  }
  ec_fft::transform_coset<G, Strips>(domain.orbit.tw, 0, input, out, size, offset, G);
}

// A logical tile consists of 32 positions in each strip. Each strip-sized
// part of that tile can occupy a complete physical FFT subtree.
template <int Strips> size_t Projected::retained_position(size_t logical) const {
  constexpr int length = Strips > 32 ? Strips : 32;
  const size_t band = size_t(n) / Strips;
  const auto within = logical & (band - 1);
  const auto flat = (logical / band) * length + (within % length);
  const auto subtree = (within / length) * length + flat / Strips;
  return size_t(reversed(unsigned(subtree), std::countr_zero(unsigned(band)))) * Strips +
         flat % Strips;
}

// Accumulate products in the native quadratic extension, reducing just once
// per output lane. The leading coefficient of every window is one.
static inline void project_full(const E (*window)[16], const S *weights, E *dst, int taps) {
  const auto &field = arithmetic().extension;
  for (int lane = 0; lane < 16; lane += 4) {
    DotProduct sums[4]{};
    for (int tap = 0; tap < taps; ++tap) {
      const auto weight = vld1q_u64(weights + 2 * tap);
      for (int j = 0; j < 4; ++j)
        sums[j].add(load_field(&window[tap + 1][lane + j]), weight);
    }
    for (int j = 0; j < 4; ++j)
      dst[lane + j] = window[0][lane + j] ^ field.finish(sums[j]);
  }
}

template <int Strips, int FixedTaps>
void Projected::encode_retained(const E *input, E *matrix, uint8_t *hashes) const {
  // Keep the two common window sizes specialized. Other widths share this loop.
  const int taps = FixedTaps ? FixedTaps : count;
  constexpr int lanes = 16, length = Strips > 32 ? Strips : 32;
  constexpr int strip_bits = std::countr_zero(unsigned(Strips));
  const int cosets = n / k, band = n / Strips, tiles = band / length;
  const int band_bits = std::countr_zero(unsigned(band));
  const auto &convert = arithmetic().extension.from_canonical;
  std::unique_ptr<E[]> coeff(new E[size_t(k) * lanes]);
  pcs_workers::ranges(size_t(k) * lanes, 1024, [&](size_t a, size_t b) {
    for (size_t i = a; i < b; ++i)
      coeff[i] = convert(input[i]);
  });
  if (cosets < pcs_workers::limit() && k >= 4 * Strips) {
    pcs_workers::ranges(cosets, 1, [&](size_t a, size_t b) {
      for (size_t c = a; c < b; ++c)
        ec_fft::radix_pair<lanes>(domain.orbit.tw, 0, coeff.get(), matrix + c * k * lanes,
                                  int(c) * k, k, k / 2, lanes);
    });
    pcs_workers::ranges(cosets * 4, 1, [&](size_t a, size_t b) {
      for (size_t j = a; j < b; ++j) {
        const int pos = int(j) * (k / 4);
        E *dst = matrix + size_t(pos) * lanes;
        upper_fft<lanes, Strips>(dst, dst, pos, k / 4);
      }
    });
  } else {
    pcs_workers::ranges(cosets, 1, [&](size_t a, size_t b) {
      for (size_t c = a; c < b; ++c)
        upper_fft<lanes, Strips>(coeff.get(), matrix + c * k * lanes, int(c) * k, k);
    });
  }
  const int workers = std::min<int>(tiles, pcs_workers::limit());
  const size_t border_size = size_t(taps) * Strips * lanes;
  std::unique_ptr<E[]> borders(new E[workers * border_size]);
  // Each worker can overwrite all its FFT blocks once these boundary values
  // are saved, even if the next worker has already projected its first tile.
  pcs_workers::ranges(workers, 1, [&](size_t a, size_t b) {
    for (size_t id = a; id < b; ++id) {
      size_t first = (id * tiles / workers) * length;
      for (int i = 0; i < taps; ++i) {
        size_t pos = size_t(reversed(unsigned(first + i) & (band - 1), band_bits)) * Strips;
        std::copy_n(matrix + pos * lanes, Strips * lanes,
                    borders.get() + id * border_size + i * Strips * lanes);
      }
    }
  });
  pcs_workers::ranges(workers, 1, [&](size_t a, size_t b) {
    using Row = E[lanes];
    std::unique_ptr<Row[]> storage(new Row[size_t(Strips) * (length + taps)]);
    auto strip = [&](int h) { return storage.get() + size_t(h) * (length + taps); };
    alignas(64) E leaf[Strips * lanes];
    for (size_t id = a; id < b; ++id) {
      const size_t first = id * tiles / workers, last = (id + 1) * tiles / workers;
      const E *border = borders.get() + ((id + 1) % workers) * border_size;
      for (size_t tile = first; tile < last; ++tile) {
        const size_t y = tile * length;
        // Wide windows can overlap more than one tile, including across workers.
        if (tile != first)
          for (int h = 0; h < Strips; ++h)
            std::memmove(strip(h), strip(h) + length, size_t(taps) * sizeof(Row));
        for (int j = tile == first ? 0 : taps; j < length + taps; ++j) {
          size_t row = y + j;
          const int pos = reversed(unsigned(row & (band - 1)), band_bits) * Strips;
          const E *from = row >= last * length ? border + (row - last * length) * Strips * lanes
                                               : matrix + size_t(pos) * lanes;
          for (int half = Strips / 2; half; half /= 4) {
            ec_fft::radix_pair<lanes>(domain.orbit.tw, 0, from, leaf, pos, Strips, half, lanes);
            from = leaf;
          }
          for (int h = 0; h < Strips; ++h) {
            const int bitrev = reversed((h + int(row >> band_bits)) & (Strips - 1), strip_bits);
            for (int col = 0; col < lanes; ++col) {
              auto x = vreinterpretq_u8_u64(load_field(leaf + bitrev * lanes + col));
              strip(h)[j][col] =
                  field_element(vreinterpretq_u64_u8(normalizers[pos + bitrev].apply(x)));
            }
          }
        }
        for (int h = 0; h < Strips; ++h) {
          const size_t first_row = size_t(h) * band + y;
          for (int segment = 0; segment < length; segment += Strips) {
            const size_t logical = first_row + segment;
            E *dst = matrix + retained_position<Strips>(logical) * lanes;
            if (full_weights) {
              for (int j = 0; j < Strips; ++j)
                project_full(strip(h) + segment + j,
                                   native_weights.data() + 2 * (logical + j) * taps,
                                   dst + j * lanes, taps);
            } else if (taps >= 24) {
              // Both adjacent convolution rows consume the same interior inputs.
              // Process those rows together so their shared loads stay in registers.
              for (int j = 0; j < Strips; j += 2) {
                const S *w0 = native_weights.data() + (logical + j) * taps;
                const S *w1 = w0 + taps;
                for (int batch = 0; batch < lanes; batch += 4) {
                  uint64x2_t lo[2][4]{}, hi[2][4]{};
                  auto add = [](poly64x2_t x, poly64x2_t weight, uint64x2_t &l, uint64x2_t &h) {
                    l ^= vreinterpretq_u64_p128(
                        vmull_p64(vgetq_lane_p64(x, 0), vgetq_lane_p64(weight, 0)));
                    h ^= vreinterpretq_u64_p128(vmull_high_p64(x, weight));
                  };
                  auto value = [&](int offset, int col) {
                    return vreinterpretq_p64_u64(
                        load_field(strip(h)[segment + j + offset] + batch + col));
                  };
                  auto first = vdupq_n_p64(w0[0]);
                  for (int col = 0; col < 4; ++col)
                    add(value(1, col), first, lo[0][col], hi[0][col]);
                  for (int t = 1; t < taps; ++t) {
                    auto a = vdupq_n_p64(w0[t]), b = vdupq_n_p64(w1[t - 1]);
                    for (int col = 0; col < 4; ++col) {
                      auto x = value(t + 1, col);
                      add(x, a, lo[0][col], hi[0][col]);
                      add(x, b, lo[1][col], hi[1][col]);
                    }
                  }
                  auto last = vdupq_n_p64(w1[taps - 1]);
                  for (int col = 0; col < 4; ++col)
                    add(value(taps + 1, col), last, lo[1][col], hi[1][col]);
                  for (int row = 0; row < 2; ++row)
                    for (int col = 0; col < 4; ++col)
                      dst[(j + row) * lanes + batch + col] =
                          strip(h)[segment + j + row][batch + col] ^
                          (E(J64Field::reduce(hi[row][col])) << 64) ^
                          J64Field::reduce(lo[row][col]);
                }
              }
            } else {
              for (int j = 0; j < Strips; ++j) {
                const S *weights = native_weights.data() + (logical + j) * taps;
                for (int batch = 0; batch < lanes; batch += 4) {
                  uint64x2_t lo[4]{}, hi[4]{};
                  for (int t = 0; t < taps; ++t) {
                    const auto by = vdupq_n_p64(weights[t]);
                    for (int col = 0; col < 4; ++col) {
                      auto x = vreinterpretq_p64_u64(
                          load_field(strip(h)[segment + j + t + 1] + batch + col));
                      lo[col] ^= vreinterpretq_u64_p128(
                          vmull_p64(vgetq_lane_p64(x, 0), vgetq_lane_p64(by, 0)));
                      hi[col] ^= vreinterpretq_u64_p128(vmull_high_p64(x, by));
                    }
                  }
                  for (int col = 0; col < 4; ++col) {
                    dst[j * lanes + batch + col] = strip(h)[segment + j][batch + col] ^
                                                   (E(J64Field::reduce(hi[col])) << 64) ^
                                                   J64Field::reduce(lo[col]);
                  }
                }
              }
            }
            hash_rows(hashes, logical, dst, Strips, lanes);
          }
        }
      }
    }
  });
}

} // namespace projection
using projection::Projected;
extern "C" {
void *projected_fft_plan(int k, int n, int width, int strips, const S *weights, size_t len) {
  return new Projected(k, n, width, strips, {weights, len});
}
void projected_encoder_drop(void *p) { delete static_cast<Projected *>(p); }

void projected_decode_rows(const E *src, E *dst, size_t len) {
  const auto &direct = arithmetic().extension.to_canonical;
  for (size_t i = 0; i < len; ++i)
    dst[i] = direct(src[i]);
}

void projected_encode_rows(const void *ptr, const E *input, E *out, size_t lanes, uint8_t *hashes) {
  const auto &plan = *static_cast<const Projected *>(ptr);
  assert(lanes == 16);
  auto encode = [&]<int Strips>() {
    switch (plan.count) {
    case 12: return plan.encode_retained<Strips, 12>(input, out, hashes);
    case 24: return plan.encode_retained<Strips, 24>(input, out, hashes);
    default: return plan.encode_retained<Strips, 0>(input, out, hashes);
    }
  };
  if (plan.storage_strips == 64)
    encode.operator()<64>();
  else
    encode.operator()<16>();
}

size_t projected_position(const Projected *p, size_t logical) {
  return p->storage_strips == 64 ? p->retained_position<64>(logical)
                                 : p->retained_position<16>(logical);
}
}
