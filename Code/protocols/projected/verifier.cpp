#include "folded_fft.hpp"
#include "window_dot.hpp"
#include "plan.hpp"

namespace projection {
// Independent reference for setup validation. Evaluate an arbitrary dense
// message using complete ECFFT cosets.
extern "C" void projected_encoder_evaluate(const void *context, const E *message, const size_t *indices,
                                     size_t count, E *out) {
  const auto &p = *static_cast<const Projected *>(context);
  struct Probe {
    size_t query;
    int tap;
    int physical;
  };
  std::vector<std::vector<Probe>> requests(p.n / p.k);
  for (size_t q = 0; q < count; ++q) {
    for (int t = 0; t < p.width; ++t) {
      const int physical = projected_physical(p, indices[q], t);
      requests[physical / p.k].push_back({q, t, physical});
    }
  }
  std::fill_n(out, count, E{0});
  Poly block(p.k);
  for (int c = 0; c < p.n / p.k; ++c) {
    if (requests[c].empty())
      continue;
    const int start = c * p.k;
    ec_fft::transform_coset<1>(p.domain.twiddles, 0, message, block.data(), p.k, start, 1);
    for (const auto &probe : requests[c]) {
      const E y = projected_scale(p.canonical_den(probe.physical), block[probe.physical - start]);
      out[probe.query] ^=
          probe.tap ? projected_scale(p.canonical_weight(indices[probe.query], probe.tap), y) : y;
    }
  }
}

template<class At>
static E project_window(const Projected &p, size_t q, At at) {
  return window_dot(p.width, [&](int t) {
    const int physical = projected_physical(p, q, t);
    const E scale = p.tap_scale(q, t, physical);
    return std::pair{at(physical), load_field(&scale)};
  }).value();
}

// With all coordinates requested, transform each coset once. Stream the
// projected symbols directly instead of storing a request per tap.
extern "C" void projected_encode_one(const Projected *p, const E *message, E *out) {
  Poly image(p->n);
  pcs_workers::ranges(p->n / p->k, 1, [&](size_t lo, size_t hi) {
    for (size_t c = lo; c < hi; ++c) {
      const int start = int(c) * p->k;
      ec_fft::transform_coset<1>(p->domain.twiddles, 0, message, image.data() + start, p->k, start, 1);
    }
  });
  pcs_workers::ranges(p->n, 64, [&](size_t lo, size_t hi) {
    for (size_t q = lo; q < hi; ++q)
      out[q] = project_window(*p, q, [&](int i) { return load_field(&image[i]); });
  });
}

extern "C" void projected_lifted(const void *context, const E *terminal, size_t terminal_size,
                           const E *point, size_t tail_len, const size_t *indices, size_t count,
                           E *out) {
  const auto &p = *static_cast<const Projected *>(context);
  assert(tail_len < 32 && (terminal_size << tail_len) == size_t(p.k));
  ec_fft::FoldedFFT fft(p.domain.twiddles, {terminal, terminal_size}, {point, tail_len});
  auto index = [&](size_t q, int t) { return projected_physical(p, indices[q], t); };
  fft.evaluate_at_indices(p.n, count, p.width, index, [&](size_t q, auto at) {
    out[q] = project_window(p, indices[q], at);
  });
}
} // namespace projection
