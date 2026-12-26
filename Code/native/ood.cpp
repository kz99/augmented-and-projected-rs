// Out-of-domain evaluation. Pairing adjacent entries introduces a per-row
// correction shared by all points and a per-point correction r + r^2.
#include "multilinear.hpp"
using mle::FactoredPoints;
namespace {
// For adjacent entries a,b with weights u,v, expand (a+v)(b+u).
// Subtracting ab (shared across points) and uv (shared across rows)
// leaves the required au + bv.
template <bool Weighted>
inline void pair_dots(const E *data, const E *weights, size_t length, size_t interleaves,
                      DotProduct (&dots)[4]) {
  for (size_t pair = 0; pair < length / 2; ++pair) {
    const E *v = data + pair * 2 * interleaves;
    if constexpr (Weighted) {
      const auto even = load_field(weights + 2 * pair), odd = load_field(weights + 2 * pair + 1);
      for (size_t j = 0; j < 4; ++j)
        dots[j].add(veorq_u64(load_field(v + j), odd),
                    veorq_u64(load_field(v + interleaves + j), even));
    } else {
      for (size_t j = 0; j < 4; ++j)
        dots[j].add(load_field(v + j), load_field(v + interleaves + j));
    }
  }
}
} // namespace

extern "C" void pcs_evaluate_many(const E *message, const E *points, size_t vars,
                                  size_t interleaves, size_t count, E *out) {
  assert(vars > 0 && interleaves % 4 == 0 && count > 0);
  const FactoredPoints point(points, nullptr, vars, count);
  const size_t tiles = point.tiles, block = point.width, answers = count * interleaves;
  const size_t tasks = std::min<size_t>(pcs_workers::limit(), std::max<size_t>(1, tiles));
  std::vector<E> partial(tasks * answers);
  pcs_workers::ranges(tasks, 1, [&](size_t first, size_t end) {
    for (size_t task = first; task < end; ++task) {
      std::vector<DotProduct> totals(answers);
      for (size_t tile = tiles * task / tasks; tile < tiles * (task + 1) / tasks; ++tile)
        for (size_t lane = 0; lane < interleaves; lane += 4) {
          const E *data = message + tile * block * interleaves + lane;
          DotProduct correction[4]{};
          pair_dots<false>(data, nullptr, block, interleaves, correction);
          E delta[4];
          for (size_t i = 0; i < 4; ++i)
            delta[i] = correction[i].value();
          for (size_t p = 0; p < count; ++p) {
            DotProduct dots[4]{};
            pair_dots<true>(data, point.low.data() + p * block, block, interleaves, dots);
            const auto high = load_field(point.high.data() + p * tiles + tile);
            for (size_t i = 0; i < 4; ++i) {
              const E reduced = dots[i].value() ^ delta[i];
              totals[p * interleaves + lane + i].add(load_field(&reduced), high);
            }
          }
        }
      for (size_t j = 0; j < answers; ++j)
        partial[task * answers + j] = totals[j].value();
    }
  });
  for (size_t p = 0; p < count; ++p) {
    const E r = points[(p + 1) * vars - 1], correction = r ^ mul(r, r);
    for (size_t lane = 0; lane < interleaves; ++lane) {
      E result = correction;
      for (size_t t = 0; t < tasks; ++t)
        result ^= partial[t * answers + p * interleaves + lane];
      out[p * interleaves + lane] = result;
    }
  }
}
