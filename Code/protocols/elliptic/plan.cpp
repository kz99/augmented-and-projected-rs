#include "plan.hpp"

namespace aug {

Plan::Plan(int k, int n, int h, int stride, int spacing, int width, bool reference)
    : k(k), n(n), h(h), stride(stride), skip(std::countr_zero(unsigned(stride))),
      domain(k, n, skip, std::countr_zero(unsigned(h))), window{h, spacing, width, {}, {}} {
  auto &orbit = domain.orbit;
  if (reference) {
    parity.resize(h);
    correction.resize(n / stride);
    message.resize(k);
    parity_scale.reserve(n);
  }
  assert(n >= 2 * k && k + h <= n && std::has_single_bit(unsigned(h)));
  assert(stride * (h - 1) < k + h && stride * h <= n);
  window.locations.resize(size_t(h - 1) * spacing + width);
  for (size_t i = 0; i < window.locations.size(); ++i)
    window.locations[i] = reversed(i & (n - 1), orbit.e);
  // Scale each nonzero message factor to one. The unique coordinate
  // with zero message factor keeps its original correction.
  std::vector<S> prefix(n + 1, 1);
  for (int i = 0; i < n; ++i)
    prefix[i + 1] = orbit.mult[i] ? prod(prefix[i], orbit.mult[i]) : prefix[i];
  S inverse = inv(prefix.back());
  for (int i = n - 1; i >= 0; --i) {
    const S factor = orbit.mult[i];
    if (factor) {
      orbit.check[i] = prod(orbit.check[i], prod(inverse, prefix[i]));
      inverse = prod(inverse, factor);
    }
  }
  for (int i = 0; i < n; ++i) {
    if (!orbit.mult[i]) {
      assert(zero_message == -1);
      zero_message = i;
    }
    if (reference)
      parity_scale.emplace_back(orbit.check[i]);
  }

  assert(zero_message >= 0);
  const auto &map = arithmetic().extension.to_canonical;
  canonical_parity.reserve(n);
  for (int i = 0; i < n; ++i)
    canonical_parity.emplace_back(map(orbit.check[i]));

  domain.finish_setup(reference);
}

// Normalize the same sampled weights once for both roles. Keep the native
// basis for the scalar reference until the setup checks have run.
void Plan::bind_weights(std::span<const uint64_t> words) {
  const size_t size = size_t(h) * window.width;
  assert(words.size() == 2 * size && canonical_masks.empty());
  auto &orbit = domain.orbit;
  if (!message.empty())
    window.masks.resize(size);
  canonical_masks.resize(size);
  const auto &map = arithmetic().extension.to_canonical;
  for (int row = 0; row < h; ++row)
    for (int u = 0; u < window.width; ++u) {
      const size_t i = size_t(row) * window.width + u;
      const int index = window.locations[row * window.spacing + u];
      const E raw = E(words[2 * i]) | (E(words[2 * i + 1]) << 64);
      const E mask = scale_small(SmallScale(orbit.den[index]), raw);
      if (!message.empty())
        window.masks[i] = mask;
      canonical_masks[i] = map(mask);
    }
  std::vector<S>().swap(orbit.den);
}

void Plan::prover_preprocessing(bool paired) {
  assert(!canonical_masks.empty());
  prover = std::make_unique<ProverTables>();
  if (!paired || n < (1 << 16) || window.width < 2 * window.spacing)
    return;
  prover->full_batch = WindowBatch(prover_window_chunk, window.spacing, window.width);
  prover->tail_batch = WindowBatch(h % prover_window_chunk, window.spacing, window.width);
  prover->pair_constants.resize(h);
  for (int j = 0; j < h; ++j) {
    const E *row = canonical_masks.data() + size_t(j) * window.width;
    DotProduct sum{};
    for (int u = (j * window.spacing) & 1; u + 1 < window.width; u += 2)
      sum.add(load_field(row + u), load_field(row + u + 1));
    prover->pair_constants[j] = sum.value();
  }
}

void Plan::verifier_preprocessing(bool use_tensor, bool lookup) {
  assert(!canonical_masks.empty());
  tensor = use_tensor;
  if (!lookup)
    return;
  assert(k == 256);
  assert(!message.empty() && verifier_generator.empty());
  verifier_generator.resize(size_t(n) * k);
  for (int j = 0; j < k; ++j) {
    message[j] = arithmetic().extension.from_canonical(E(1));
    scalar_encode();
    for (int row = 0; row < n; ++row)
      verifier_generator[size_t(row) * k + j] = arithmetic().extension.to_canonical(values[row]);
    message[j] = 0;
  }
}

} // namespace aug

using aug::Plan;
extern "C" {
void *elliptic_fft_plan(int k, int n, int h, int stride, int spacing, int width, bool reference) {
  return new Plan(k, n, h, stride, spacing, width, reference);
}
void elliptic_bind_weights(Plan *p, const uint64_t *words, size_t len) {
  p->bind_weights({words, len});
}
void prover_preprocessing(Plan *p, bool paired) { p->prover_preprocessing(paired); }
void verifier_preprocessing(Plan *p, bool tensor, bool lookup) {
  p->verifier_preprocessing(tensor, lookup);
}
void elliptic_encoder_drop(Plan *p) { delete p; }

// A terminal without a lookup still uses the scalar reference.
void pcs_finish_elliptic_checks(Plan *p) {
  std::vector<SmallScale>().swap(p->parity_scale);
  p->domain.release_native();
  for (auto *v : {&p->window.masks, &p->message, &p->values, &p->correction, &p->parity})
    Poly().swap(*v);
}
}
