#include "plan.hpp"

namespace projection {
// The active blocks at level h have length h. A missing child represents
// a zero vector and never has to be cleared or read from scratch memory.
struct WeightedPosition {
  int offset;
  E value;
};

template <bool Accumulate>
static void transpose_level(const Projected &p, int coset, int level, int half, E *block, E *dest,
                            const std::vector<int> &active, std::vector<int> &next) {
  next.clear();
  for (size_t i = 0; i < active.size();) {
    const int start = active[i] & ~(2 * half - 1);
    const bool lower = active[i] == start;
    i += lower;
    const bool upper = i < active.size() && active[i] == start + half;
    i += upper;
    const auto &scale = p.domain.twiddles[level][(coset * p.k + start) / (2 * half)];
    if (lower && upper)
      ec_fft::transpose_block<true, true, Accumulate>(block + start, dest + start, half, half,
                                                      scale);
    else if (lower)
      ec_fft::transpose_block<true, false, Accumulate>(block + start, dest + start, half, half,
                                                       scale);
    else
      ec_fft::transpose_block<false, true, Accumulate>(block + start, dest + start, half, half,
                                                       scale);
    if constexpr (!Accumulate)
      next.push_back(start);
  }
}

static void sum_coset(const Projected &p, int coset, std::vector<WeightedPosition> &entries,
                      E *scratch, E *sum, std::vector<int> &active, std::vector<int> &next) {
  std::sort(entries.begin(), entries.end(),
            [](const auto &a, const auto &b) { return a.offset < b.offset; });
  active.clear();
  for (const auto &entry : entries) {
    if (!active.empty() && active.back() == entry.offset)
      scratch[entry.offset] ^= entry.value;
    else {
      active.push_back(entry.offset);
      scratch[entry.offset] = entry.value;
    }
  }
  if (active.empty())
    return;
  if (p.k == 1) {
    sum[0] ^= scratch[0];
    return;
  }
  for (int half = 1, level = 0; half < p.k; half *= 2, ++level) {
    if (half == p.k / 2) {
      transpose_level<true>(p, coset, level, half, scratch, sum, active, next);
    } else {
      transpose_level<false>(p, coset, level, half, scratch, scratch, active, next);
      active.swap(next);
    }
  }
}

// Transpose only the butterflies reachable from a queried window. Process
// one message-sized coset at a time to bound scratch memory by O(k).
extern "C" void projected_encoder_weights(const void *context, const size_t *indices, const E *scales,
                                    size_t count, E *out) {
  const auto &p = *static_cast<const Projected *>(context);
  using Contribution = WeightedPosition;
  const int cosets = p.n / p.k;
  std::vector<std::vector<Contribution>> batches(cosets);
  std::fill_n(out, p.k, E{0});
  for (size_t q = 0; q < count; ++q) {
    for (int t = 0; t < p.width; ++t) {
      const int physical = projected_physical(p, indices[q], t);
      const E contribution = projected_scale(p.tap_scale(indices[q], t, physical), scales[q]);
      batches[physical / p.k].push_back({physical % p.k, contribution});
    }
  }
  const size_t groups = std::min<size_t>(cosets, p.k >= 4096 ? pcs_workers::limit() : 1);
  std::vector<Poly> partial(groups);
  pcs_workers::ranges(groups, 1, [&](size_t a, size_t b) {
    for (size_t g = a; g < b; ++g) {
      if (g)
        partial[g].resize(p.k);
      E *sum = g ? partial[g].data() : out;
      const int first = int(g * cosets / groups), end = int((g + 1) * cosets / groups);
      std::unique_ptr<E[]> scratch(new E[p.k]);
      std::vector<int> active, next;
      for (int coset = first; coset < end; ++coset)
        sum_coset(p, coset, batches[coset], scratch.get(), sum, active, next);
    }
  });
  pcs_workers::ranges(p.k, 4096, [&](size_t first, size_t end) {
    for (size_t g = 1; g < groups; ++g)
      disjoint_xor(out + first, partial[g].data() + first, end - first);
  });
}

} // namespace projection
