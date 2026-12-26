#pragma once
#include "field.hpp"
#include "canonical_scale.hpp"
#include "dot_product.hpp"

// Equality weights use the last coordinate as the low index bit.
namespace mle {
inline void expand_eq(E *table, const E *point, size_t variables, E scale) {
  table[0] = scale;
  size_t size = 1;
  for (size_t i = variables; i > 0; --i) {
    const CanonicalScale multiplier(point[i - 1]);
    for (size_t j = 0; j < size; ++j) {
      const auto lower = load_field(table + j);
      const auto upper = multiplier.apply(lower);
      table[j] = field_element(veorq_u64(lower, upper));
      table[size + j] = field_element(upper);
    }
    size *= 2;
  }
}

// Split each Boolean equality vector as hi[t] * lo[j]. Only the two much
// shorter factors are expanded. The prefix scalar multiplies one reduced
// inner product per tile and lane instead of a full vector of weights.
struct FactoredPoints {
  size_t width, tiles;
  std::vector<E> high, low;
  FactoredPoints(const E *points, const E *scales, size_t vars, size_t count)
      : width(size_t(1) << std::min<size_t>(7, vars)), tiles((size_t(1) << vars) / width),
        high(count * tiles), low(count * width) {
    const size_t bits = std::countr_zero(width);
    for (size_t p = 0; p < count; ++p) {
      expand_eq(high.data() + p * tiles, points + p * vars, vars - bits, scales ? scales[p] : 1);
      expand_eq(low.data() + p * width, points + (p + 1) * vars - bits, bits, 1);
    }
  }
};

} // namespace mle
