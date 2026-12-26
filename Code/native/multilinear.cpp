// The transpose of batched MLE evaluation uses the same equality factors.
#include "multilinear.hpp"
#include "window_dot.hpp"
using mle::FactoredPoints;

// The 256-symbol terminal is a 16 x 16 table. Expand only the two
// four-coordinate equality vectors and reduce each dot product once.
extern "C" void pcs_terminal_mle(const E *values, const E *point, E *out) {
  E low[16], high[16], rows[16];
  mle::expand_eq(low, point + 4, 4, 1);
  mle::expand_eq(high, point, 4, 1);
  for (int i = 0; i < 16; ++i)
    rows[i] = contiguous_dot(values + 16 * i, low, 16);
  *out = contiguous_dot(rows, high, 16);
}

extern "C" void pcs_add_terms_factored(const E *points, const E *scales, size_t vars,
                                       size_t count, E *output) {
  const FactoredPoints point(points, scales, vars, count);
  pcs_workers::ranges(point.tiles, 4, [&](size_t first, size_t end) {
    for (size_t tile = first; tile < end; ++tile)
      for (size_t j = 0; j < point.width; j += 4) {
        DotProduct dot[4]{};
        for (size_t p = 0; p < count; ++p) {
          const auto hi = load_field(point.high.data() + p * point.tiles + tile);
          const E *lo = point.low.data() + p * point.width + j;
          for (size_t i = 0; i < 4; ++i)
            dot[i].add(hi, load_field(lo + i));
        }
        E *dest = output + tile * point.width + j;
        for (size_t i = 0; i < 4; ++i)
          dest[i] ^= dot[i].value();
      }
  });
}
