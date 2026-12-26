// Dot products on contiguous vectors and row-major matrices.
#include "dot_product.hpp"
#include "workers.hpp"
extern "C" {
void pcs_dot_product(const E *a, const E *b, size_t size, E *out) {
  DotProduct sums[4];
  size_t i = 0;
  for (; i + 4 <= size; i += 4)
    for (size_t lane = 0; lane < 4; ++lane)
      sums[lane].add(load_field(a + i + lane), load_field(b + i + lane));
  for (; i < size; ++i)
    sums[0].add(load_field(a + i), load_field(b + i));
  const auto left = DotProduct::combine(sums[0], sums[1]);
  const auto right = DotProduct::combine(sums[2], sums[3]);
  *out = DotProduct::combine(left, right).value();
}

void pcs_fold_interleaves(const E *message, const E *coefficients, E *out, size_t k,
                          size_t interleaves) {
  pcs_workers::ranges(k, 256, [&](size_t first, size_t end) {
    for (size_t i = first; i < end; ++i)
      pcs_dot_product(message + i * interleaves, coefficients, interleaves, out + i);
  });
}
}
