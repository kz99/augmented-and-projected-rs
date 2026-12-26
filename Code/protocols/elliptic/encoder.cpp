#include "row_hash.hpp"
#include "plan.hpp"

namespace aug {
static int window_tile() {return int(pcs_workers::settings.window_tile);}

template <int Rows, bool Contiguous>
static void window_dot(const E *values, const E *weight, const int *location, E *dest, int width,
                       int rows) {
  rows = Rows ? Rows : rows;
  for (int a = 0; a < rows; a += 4) {
    DotProduct sum[4]{};
    for (int u = 0; u < width; ++u) {
      const auto scalar = load_field(weight + u);
      const E *src = values + size_t(Contiguous ? u : location[u]) * rows + a;
      for (int lane = 0; lane < 4; ++lane)
        sum[lane].add(load_field(src + lane), scalar);
    }
    for (int lane = 0; lane < 4; ++lane)
      dest[a + lane] = sum[lane].value();
  }
}

template <int Rows>
static void window_checks(const Windows &window, const E *values, const E *masks, E *parities,
                          int rows) {
  rows = Rows ? Rows : rows;
  if (window_tile() <= 0 || size_t(window.count) * window.width * rows < (1 << 18)) {
    pcs_workers::ranges(window.count, 16, [&](size_t first_task, size_t end_task) {
      for (size_t task = first_task; task < end_task; ++task) {
        const int j = int(task);
        window_dot<Rows, false>(values, masks + size_t(j) * window.width,
                                window.locations.data() + j * window.spacing,
                                parities + size_t(j) * rows, window.width, rows);
      }
    });
    return;
  }
  // Window starts are in geometric order, which is bit-reversed relative
  // to the FFT. Copy a contiguous range of taps once per cache-sized group.
  const int per_group = std::max(1, window_tile() / (rows * window.spacing));
  pcs_workers::ranges(
      (window.count + per_group - 1) / per_group, 1, [&](size_t first_task, size_t end_task) {
        Poly contiguous_windows;
        for (size_t task = first_task; task < end_task; ++task) {
          const int start = int(task) * per_group;

          const int count = std::min(per_group, window.count - start);
          const int columns = (count - 1) * window.spacing + window.width;
          contiguous_windows.resize(size_t(columns) * rows);
          const int *location = window.locations.data() + start * window.spacing;
          for (int j = 0; j < columns; ++j)
            std::copy_n(values + size_t(location[j]) * rows, rows,
                        contiguous_windows.data() + size_t(j) * rows);
          for (int i = 0; i < count; ++i) {
            const int j = start + i;
            window_dot<Rows, true>(contiguous_windows.data() + size_t(i) * window.spacing * rows,
                                   masks + size_t(j) * window.width, nullptr,
                                   parities + size_t(j) * rows, window.width, rows);
          }
        }
      });
}

void Plan::paired_prover_windows(const E *values, E *out) const {
  constexpr int rows = 16;
  const E *masks = canonical_masks.data();
  const E *constants = prover->pair_constants.data();
  pcs_workers::ranges(
      (window.count + prover_window_chunk - 1) / prover_window_chunk, 1,
      [&](size_t first_task, size_t end_task) {
        Poly contiguous_windows, prefix;
        for (size_t task = first_task; task < end_task; ++task) {
          const int first = int(task) * prover_window_chunk;

          const int count = std::min(prover_window_chunk, window.count - first);
          const auto &layout =
              count == prover_window_chunk ? prover->full_batch : prover->tail_batch;
          const int length = (count - 1) * window.spacing + window.width;
          contiguous_windows.resize(size_t(length) * rows);
          for (int i = 0; i < length; ++i) {
            const int point = window.locations[first * window.spacing + i];
            std::copy_n(values + size_t(point) * rows, rows,
                        contiguous_windows.data() + size_t(i) * rows);
          }
          prefix.resize(layout.boundaries.size() * rows);
          std::fill_n(prefix.data(), rows, E{0});
          for (size_t s = 1; s < layout.boundaries.size(); ++s) {
            const E *before = prefix.data() + (s - 1) * rows;
            E *after = prefix.data() + s * rows;
            for (int lane = 0; lane < rows; lane += 4) {
              DotProduct common[4]{};
              for (int p = layout.boundaries[s - 1]; p < layout.boundaries[s]; ++p) {
                const E *x = contiguous_windows.data() + size_t(2 * p) * rows + lane;
                for (int t = 0; t < 4; ++t)
                  common[t].add(load_field(x + t), load_field(x + rows + t));
              }
              for (int t = 0; t < 4; ++t)
                after[lane + t] = before[lane + t] ^ common[t].value();
            }
          }
          for (int j = 0; j < count; ++j) {
            const int row = first + j, start = j * window.spacing, end = start + window.width;
            const E *mask = masks + size_t(row) * window.width;
            const E *left = prefix.data() + size_t(layout.left[j]) * rows;
            const E *right = prefix.data() + size_t(layout.right[j]) * rows;
            E *dest = out + size_t(row) * rows;
            for (int lane = 0; lane < rows; lane += 4) {
              DotProduct dots[4]{};
              for (int p = (start + 1) / 2; p < end / 2; ++p) {
                const E *x = contiguous_windows.data() + size_t(2 * p) * rows + lane;
                const auto a = load_field(mask + 2 * p - start),
                           b = load_field(mask + 2 * p - start + 1);
                for (int t = 0; t < 4; ++t)
                  dots[t].add(veorq_u64(load_field(x + t), b),
                              veorq_u64(load_field(x + rows + t), a));
              }
              if (start & 1) {
                const E *point = contiguous_windows.data() + size_t(start) * rows + lane;
                for (int t = 0; t < 4; ++t)
                  dots[t].add(load_field(point + t), load_field(mask));
              }
              if (end & 1) {
                const E *point = contiguous_windows.data() + size_t(end - 1) * rows + lane;
                for (int t = 0; t < 4; ++t)
                  dots[t].add(load_field(point + t), load_field(mask + window.width - 1));
              }
              for (int t = 0; t < 4; ++t)
                dest[lane + t] =
                    dots[t].value() ^ left[lane + t] ^ right[lane + t] ^ constants[row];
            }
          }
        }
      });
}

void Plan::encode(const E *input, E *out, uint8_t *digests) {
  constexpr int rows = 16;
  const int coset_count = n / k;
  const bool split = pcs_workers::limit() > 1 && coset_count <= 4 * pcs_workers::limit() &&
                     k * rows >= 32768 && k >= 16;
  if (split)
    ec_fft::transform_head<rows>(domain.twiddles, 0, input, out, k, rows, coset_count);
  const int subtree = split ? k / 4 : k;
  pcs_workers::jobs(n / subtree, [&](size_t task) {
    const int start = task * subtree;
    E *dest = out + size_t(start) * rows;
    ec_fft::depth_first<rows>(domain.twiddles, 0, split ? dest : input, dest, subtree, start, rows);
  });

  prover->interleaved_parities.resize(size_t(h) * rows);
  E *checks = prover->interleaved_parities.data();
  if (prover->pair_constants.empty())
    window_checks<rows>(window, out, canonical_masks.data(), checks, rows);
  else
    paired_prover_windows(out, checks);
  // The windows read the raw message transform. Clear the exceptional
  // output here after those checks have been computed.
  std::fill_n(out + size_t(zero_message) * rows, rows, E{0});
  const int cosets = n / stride / h;
  const bool split_patch = cosets < pcs_workers::limit() && h * rows >= 32768 && h >= 16;
  const int part_size = split_patch ? h / 4 : h;
  if (split_patch) {
    prover->interleaved_corrections.resize(size_t(h) * cosets * rows);
    ec_fft::transform_head<rows>(domain.twiddles, skip, prover->interleaved_parities.data(),
                                 prover->interleaved_corrections.data(), h, rows, cosets);
  }
  pcs_workers::ranges(n / stride / part_size, 1, [&](size_t lo, size_t hi) {
    Poly scratch(split_patch ? 0 : size_t(h) * rows);
    for (size_t part = lo; part < hi; ++part) {
      const int start = int(part) * part_size;
      E *corrections = split_patch ? prover->interleaved_corrections.data() + size_t(start) * rows
                                   : scratch.data();
      ec_fft::transform_coset<rows>(domain.twiddles, skip,
                                    split_patch ? corrections : prover->interleaved_parities.data(),
                                    corrections, part_size, start, rows);
      const int chunk = std::max(1, (1 << 12) / (stride * rows));
      for (int first = 0; first < part_size; first += chunk) {
        const int last = std::min(part_size, first + chunk);
        for (int j = first; j < last; ++j) {
          const E *patch = corrections + size_t(j) * rows;
          for (int u = 0; u < stride; ++u) {
            const int i = (start + j) * stride + u;
            E *dest = out + size_t(i) * rows;
            const auto factor = canonical_parity[i];
            for (int lane = 0; lane < rows; ++lane)
              vst1q_u64(reinterpret_cast<uint64_t *>(dest + lane),
                        veorq_u64(load_field(dest + lane), factor.apply(load_field(patch + lane))));
          }
        }
        {
          const size_t row = size_t(start + first) * stride;
          hash_rows(digests, row, out + row * rows, size_t(last - first) * stride, rows);
        }
      }
    }
  });
}

} // namespace aug

extern "C" void elliptic_encode_rows(aug::Plan *plan, const E *input, E *out, size_t rows,
                                   uint8_t *digests) {
  assert(rows == 16 && plan->prover);
  plan->encode(input, out, digests);
}
