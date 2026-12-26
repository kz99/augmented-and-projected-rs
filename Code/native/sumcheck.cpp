#include "field.hpp"
// Compute the constant and quadratic coefficients for a product sumcheck.
// The linear coefficient follows from the sum carried from the last round.
#include "canonical_scale.hpp"
#include "dot_product.hpp"
extern "C" {
void pcs_sumcheck_coefficients(const E *table, const E *weights, size_t pairs, E *coeff) {
  const size_t tasks = std::min<size_t>(pcs_workers::limit(), (pairs + 1023) / 1024);
  std::vector<std::array<DotProduct, 2>> partial(tasks);
  pcs_workers::ranges(tasks, 1, [&](size_t lo, size_t hi) {
    for (size_t t = lo; t < hi; t++) {
      DotProduct z[2]{}, inf[2]{};
      for (size_t i = pairs * t / tasks; i < pairs * (t + 1) / tasks; i++) {
        const auto a = load_field(table + 2 * i), b = load_field(table + 2 * i + 1);
        const auto c = load_field(weights + 2 * i), d = load_field(weights + 2 * i + 1);
        z[i % 2].add(a, c);
        inf[i % 2].add(veorq_u64(a, b), veorq_u64(c, d));
      }
      partial[t][0] = DotProduct::combine(z[0], z[1]);
      partial[t][1] = DotProduct::combine(inf[0], inf[1]);
    }
  });
  DotProduct z{}, inf{};
  for (const auto &p : partial) {
    z = DotProduct::combine(z, p[0]);
    inf = DotProduct::combine(inf, p[1]);
  }
  coeff[0] = z.value();
  coeff[1] = inf.value();
}

static void scalar_fold_two_tables(const E *a, const E *w, E *out, E *weights, size_t pairs,
                                   const E *challenge) {
  const CanonicalScale s(*challenge);
  pcs_workers::ranges(pairs, 1024, [&](size_t first, size_t end) {
    for (size_t i = first; i < end; ++i) {
      const auto a0 = load_field(a + i * 2), w0 = load_field(w + i * 2);
      out[i] =
          field_element(veorq_u64(a0, s.apply(veorq_u64(a0, load_field(a + i * 2 + 1)))));
      weights[i] =
          field_element(veorq_u64(w0, s.apply(veorq_u64(w0, load_field(w + i * 2 + 1)))));
    }
  });
}

// Once the challenge is known, four old rows determine two adjacent folded
// rows and their contribution to the following round's polynomial.
void pcs_sumcheck_fold_and_next(const E *a, const E *w, E *next_a, E *next_w, size_t pairs,
                                const E *gamma, E *next_coeff) {
  if (!next_coeff) {
    scalar_fold_two_tables(a, w, next_a, next_w, pairs, gamma);
    return;
  }
  assert(pairs >= 2 && pairs % 2 == 0);
  const size_t cells = pairs / 2;
  const size_t tasks = std::min<size_t>(pcs_workers::limit(), (cells + 511) / 512);
  const CanonicalScale scale(*gamma);
  std::vector<std::array<DotProduct, 2>> partial(tasks);
  pcs_workers::ranges(tasks, 1, [&](size_t first, size_t end) {
    for (size_t task = first; task < end; ++task) {
      DotProduct zero[2]{}, infinity[2]{};
      for (size_t cell = cells * task / tasks; cell < cells * (task + 1) / tasks; ++cell) {
        const size_t i = cell * 4;
        const auto fold = [&](const E *data, size_t j) {
          auto low = load_field(data + j);
          return low ^ scale.apply(low ^ load_field(data + j + 1));
        };
        auto x0 = fold(a, i), x1 = fold(a, i + 2), y0 = fold(w, i), y1 = fold(w, i + 2);
        next_a[cell * 2] = field_element(x0);
        next_a[cell * 2 + 1] = field_element(x1);
        next_w[cell * 2] = field_element(y0);
        next_w[cell * 2 + 1] = field_element(y1);
        zero[cell % 2].add(x0, y0);
        infinity[cell % 2].add(x0 ^ x1, y0 ^ y1);
      }
      partial[task][0] = DotProduct::combine(zero[0], zero[1]);
      partial[task][1] = DotProduct::combine(infinity[0], infinity[1]);
    }
  });
  DotProduct zero{}, infinity{};
  for (const auto &part : partial) {
    zero = DotProduct::combine(zero, part[0]);
    infinity = DotProduct::combine(infinity, part[1]);
  }
  next_coeff[0] = zero.value();
  next_coeff[1] = infinity.value();
}
}
