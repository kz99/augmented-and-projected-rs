#pragma once
#include "elliptic_fft.hpp"
#include <span>
#include <utility>

namespace ec_fft {
// Evaluate terminal (x) eq(point) in physical FFT order. The first part
// is a short transform per coset. Each remaining level consumes one
// coordinate, either expanding both children or following one branch.
class FoldedFFT {
  const EcTwiddles &tw;
  std::span<const E> terminal;
  std::vector<CanonicalScale> challenges;
  const int levels, suffix, k;

  std::pair<uint64x2_t, uint64x2_t> children(uint64x2_t v, int level, int block) const {
    const auto high = challenges[levels - 1 - level].apply(v);
    const auto right = v ^ tw[level][block].apply(high);
    return {right ^ high, right};
  }

public:
  FoldedFFT(const EcTwiddles &tw, std::span<const E> terminal, std::span<const E> point)
      : tw(tw), terminal(terminal), levels(int(point.size())), suffix(1 << levels),
        k(int(terminal.size()) * suffix) {
    assert(std::has_single_bit(terminal.size()) && levels <= int(tw.size()));
    challenges.reserve(levels);
    for (E x : point)
      challenges.emplace_back(x);
  }

  void evaluate_prefix(int coset, E *dest) const {
    const int length = int(terminal.size());
    transform_coset<1>(tw, levels, terminal.data(), dest, length, coset * length, 1);
  }

  // Optional explicit equality weights retain the small-instance kernel.
  // Large instances can write directly in tiles of 16 orbit positions.
  void expand_all(int n, Poly &out, bool tiled, const E *equality = nullptr) const {
    assert(n % k == 0 && (!tiled || (!equality && n / suffix >= 16)));
    const int groups = n / suffix;
    Poly prefix(groups);
    for (int c = 0; c < n / k; ++c)
      evaluate_prefix(c, prefix.data() + c * terminal.size());
    if (out.size() < size_t(n))
      out.resize(n);
    auto expand = [&](int group, E *dst) {
      if (equality) {
        transform_coset<1>(tw, 0, equality, dst, suffix, group * suffix, 1);
        const CanonicalScale scale(prefix[group]);
        for (int i = 0; i < suffix; ++i)
          dst[i] = scale_small(scale, dst[i]);
        return;
      }
      dst[0] = prefix[group];
      int active = 1;
      for (int level = levels - 1; level >= 0; --level, active *= 2) {
        for (int j = active - 1; j >= 0; --j) {
          const auto [left, right] = children(load_field(dst + j), level, group * active + j);
          dst[2 * j] = field_element(left);
          dst[2 * j + 1] = field_element(right);
        }
      }
    };
    if (!tiled) {
      pcs_workers::ranges(groups, 4, [&](size_t lo, size_t hi) {
        for (int g = int(lo); g < int(hi); ++g)
          expand(g, out.data() + g * suffix);
      });
      return;
    }
    constexpr int lanes = 16;
    const int blocks = groups / lanes;
    pcs_workers::ranges(blocks, 1, [&](size_t lo, size_t hi) {
      Poly tile(size_t(lanes) * suffix);
      for (int b = int(lo); b < int(hi); ++b) {
        for (int lane = 0; lane < lanes; ++lane)
          expand(b + reversed(lane, 4) * blocks, tile.data() + lane * suffix);
        E *dst = out.data() + size_t(b) * suffix * lanes;
        // Copy a cache line from each lane before advancing to the next
        // block. The largest lanes are 64 KiB apart and alias cache sets.
        constexpr int block = 8;
        for (int first = 0; first < suffix; first += block)
          for (int lane = 0; lane < lanes; ++lane)
            for (int leaf = first; leaf < std::min(suffix, first + block); ++leaf)
              dst[size_t(leaf) * lanes + lane] = tile[size_t(lane) * suffix + leaf];
      }
    });
  }

  // The consumer can contract a whole window without a second values array.
  template <class Index, class Consume>
  void evaluate_at_indices(int n, size_t count, int width, Index index, Consume consume) const {
    assert(n % k == 0);
    // One contiguous table for the cosets touched by the queried windows.
    std::vector<int> slot(n / k, -1);
    int used = 0;
    for (size_t q = 0; q < count; ++q)
      for (int t = 0; t < width; ++t) {
        int &entry = slot[index(q, t) / k];
        if (entry < 0)
          entry = used++;
      }
    Poly prefixes(size_t(used) * terminal.size());
    pcs_workers::ranges(slot.size(), 4, [&](size_t lo, size_t hi) {
      for (size_t c = lo; c < hi; ++c)
        if (slot[c] >= 0)
          evaluate_prefix(int(c), prefixes.data() + size_t(slot[c]) * terminal.size());
    });
    const auto at = [&](int physical) {
      const E *prefix = prefixes.data() + size_t(slot[physical / k]) * terminal.size();
      auto v = load_field(prefix + ((physical % k) >> levels));
      for (int level = levels - 1; level >= 0; --level) {
        const auto [left, right] = children(v, level, physical >> (level + 1));
        v = ((physical >> level) & 1) ? right : left;
      }
      return v;
    };
    pcs_workers::ranges(count, 4, [&](size_t lo, size_t hi) {
      for (size_t q = lo; q < hi; ++q)
        consume(q, at);
    });
  }
};
} // namespace ec_fft
