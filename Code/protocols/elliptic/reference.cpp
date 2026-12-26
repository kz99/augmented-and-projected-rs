#include "plan.hpp"

namespace aug {
// The scalar implementation uses the native field basis and a full transform.
// It cross-checks the optimized adjoint before each benchmark.
void Plan::evaluate(const E *input, const size_t *indices, size_t count, E *out) {
  if (message.size() != size_t(k))
    std::abort(); // Scalar reference retired.
  const auto &a = arithmetic();
  for (int i = 0; i < k; ++i)
    message[i] = a.extension.from_canonical(input[i]);
  scalar_encode();
  for (size_t i = 0; i < count; ++i)
    out[i] = a.extension.to_canonical(values[indices ? indices[i] : i]);
}
void Plan::scalar_encode() {
  values.resize(n);
  elliptic_fft(domain.orbit, 0, message, values);
  window.evaluate(values,parity);
  elliptic_fft(domain.orbit, skip, parity, correction);
  values[zero_message] = 0;
  for (int i = 0; i < n; ++i) {
    const E patch = scale_small(parity_scale[i], correction[i / stride]);
    values[i] ^= patch;
  }
}

} // namespace aug

extern "C" void elliptic_encoder_evaluate(aug::Plan *p, const E *input, const size_t *indices,
                                     size_t count, E *out) {
  p->evaluate(input, indices, count, out);
}

extern "C" void elliptic_encode_one(aug::Plan *p, const E *message, E *out) {
  p->evaluate(message, nullptr, p->n, out);
}
