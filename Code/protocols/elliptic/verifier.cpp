#include "folded_fft.hpp"
#include "plan.hpp"

namespace aug {
void Plan::lookup_generator(const E *input, const size_t *indices, size_t count, E *out) const {
  assert(verifier_generator.size() == size_t(n) * k);
  for (size_t i = 0; i < count; ++i) {
    const E *row = verifier_generator.data() + indices[i] * k;
    out[i] = contiguous_dot(input, row, k);
  }
}

void Plan::contract_windows(const E *values, const E *weights, DotProduct &sum, bool tiled) const {
  const E *masks = canonical_masks.data();
  constexpr int lanes = 16;
  const int chunk = std::max(1, 4096 / window.spacing);
  const int block_mask = n / lanes - 1;
  std::mutex reduction;
  pcs_workers::ranges((window.count + chunk - 1) / chunk, 1, [&](size_t low, size_t high) {
    Poly gathered;
    DotProduct local{};
    for (int first = int(low) * chunk; first < std::min(window.count, int(high) * chunk);
         first += chunk) {
      const int count = std::min(chunk, window.count - first);
      const int start = first * window.spacing;
      const int begin = tiled ? start & ~(lanes - 1) : start;
      if (tiled) {
        const int end = (first + count - 1) * window.spacing + window.width;
        const int runs = (end - begin + lanes - 1) / lanes;
        gathered.resize(runs * lanes);
        for (int r = 0; r < runs; ++r) {
          const int pos = (begin + r * lanes) & (n - 1);
          const int block = reversed(pos, domain.orbit.e) & block_mask;
          std::copy_n(values + size_t(block) * lanes, lanes, gathered.data() + r * lanes);
        }
      } else {
        const int length = (count - 1) * window.spacing + window.width;
        gathered.resize(length);
        for (int i = 0; i < length; ++i)
          gathered[i] = values[window.locations[start + i]];
      }
      for (int j = 0; j < count; ++j) {
        const E weight = weights[first + j];
        if (!weight)
          continue;
        const E *points = gathered.data() + (start - begin) + j * window.spacing;
        const E *mask = masks + size_t(first + j) * window.width;
        const E value = contiguous_dot(points, mask, window.width);
        local.add(load_field(&value), load_field(&weight));
      }
    }
    std::lock_guard guard(reduction);
    sum = DotProduct::combine(sum, local);
  });
}

E Plan::factored_evaluate(const E *terminal, const E *suffix, int suffix_size,
                          const size_t *indices, const E *scales, size_t count,
                          const E *point) const {
  Poly local_image;
  thread_local Poly image_scratch;
  const bool tiled = tensor && n >= (1 << 18) && n / suffix_size >= 16;
  Poly &main = tiled ? image_scratch : local_image;
  const size_t depth = std::countr_zero(unsigned(suffix_size));
  ec_fft::FoldedFFT fft(domain.twiddles, {terminal, size_t(k / suffix_size)}, {point, depth});
  fft.expand_all(n, main, tiled, tensor ? nullptr : suffix);
  DotProduct sum{};
  for (size_t i = 0; i < count; ++i) {
    const auto point = indices[i];
    const E weight = scales[i];
    if (point != size_t(zero_message))
      sum.add(load_field(main.data() + (tiled ? ((point & (n / 16 - 1)) * 16 +
                                                 reversed(unsigned(point) / (n / 16), 4))
                                              : point)),
              load_field(&weight));
  }
  const Poly parity_weights = sampled_corrections(indices, scales, count);
  if (tensor)
    contract_windows(main.data(), parity_weights.data(), sum, tiled);
  else {
    const E *values = main.data();
    const E *masks = canonical_masks.data();
    for (int j = 0; j < window.count; ++j) {
      const E *weight = parity_weights.data() + j;
      if (!*weight)
        continue;
      const int *locations = window.locations.data() + j * window.spacing;
      const E *mask = masks + size_t(j) * window.width;
      const E reply = window_dot(window.width, [&](int u) {
                        return std::pair{load_field(values + locations[u]), load_field(mask + u)};
                      }).value();
      sum.add(load_field(&reply), load_field(weight));
    }
  }
  return sum.value();
}

} // namespace aug

extern "C" {
void pcs_lookup_verifier_generator(const aug::Plan *p, const E *input, const size_t *indices,
                                   size_t count, E *out) {
  p->lookup_generator(input, indices, count, out);
}
void pcs_elliptic_evaluate_tensor(const aug::Plan *p, const E *terminal, const E *suffix,
                                  int suffix_size, const E *point, const size_t *indices,
                                  const E *scales, size_t count, E *out) {
  *out = p->factored_evaluate(terminal, suffix, suffix_size, indices, scales, count, point);
}
}
