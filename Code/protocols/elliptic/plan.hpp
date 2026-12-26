#pragma once
#include "fft_domain.hpp"
#include "window_dot.hpp"
#include "transpose_fft.hpp"

#include <memory>
#include <span>

namespace aug {
using ec_fft::elliptic_fft;
using ec_fft::scale_small;

struct Windows {
  int count, spacing, width;
  Poly masks;
  std::vector<int> locations;
  void evaluate(const Poly &out, Poly &parity) const {
    for (int row = 0; row < count; ++row) {
      const auto dot = window_dot(width, [&](int u) {
        return std::pair{load_field(&out[locations[row * spacing + u]]),
                         load_field(&masks[size_t(row) * width + u])};
      });
      parity[row] = arithmetic().extension.finish(dot);
    }
  }
};
struct WindowBatch {
  std::vector<int> boundaries, left, right;
  explicit WindowBatch() = default;
  WindowBatch(int count, int spacing, int width) {
    for (int j = 0; j < count; ++j) {
      boundaries.push_back((j * spacing + 1) / 2);
      boundaries.push_back((j * spacing + width) / 2);
    }
    std::sort(boundaries.begin(), boundaries.end());
    boundaries.erase(std::unique(boundaries.begin(), boundaries.end()), boundaries.end());
    for (int j = 0; j < count; ++j) {
      left.push_back(std::lower_bound(boundaries.begin(), boundaries.end(), (j * spacing + 1) / 2) -
                     boundaries.begin());
      right.push_back(
          std::lower_bound(boundaries.begin(), boundaries.end(), (j * spacing + width) / 2) -
          boundaries.begin());
    }
  }
};

static constexpr int prover_window_chunk = 32;

// All supported schedules have n >= 4k. One orbit covers both the
// message evaluations and the cyclic windows.
struct Plan {
  const int k, n, h, stride, skip;
  ec_fft::Domain domain;
  int zero_message = -1;
  Windows window;
  std::vector<CanonicalScale> canonical_parity;
  Poly canonical_masks;

  // Persistent prover tables and reusable scratch.
  struct ProverTables {
    WindowBatch full_batch, tail_batch;
    Poly pair_constants;
    Poly interleaved_parities, interleaved_corrections;
  };
  std::unique_ptr<ProverTables> prover;

  // Verifier strategy and optional terminal lookup.
  bool tensor = false;
  Poly verifier_generator;

  // Scalar reference for validation and for terminals without lookup.
  Poly parity, correction, values, message;
  std::vector<SmallScale> parity_scale;

  Plan(int k, int n, int h, int stride, int spacing, int width, bool reference);
  void bind_weights(std::span<const uint64_t> words);
  void prover_preprocessing(bool paired);
  void verifier_preprocessing(bool use_tensor, bool lookup);
  void encode(const E *input, E *out, uint8_t *digests);
  void evaluate(const E *input, const size_t *indices, size_t count, E *out);
  void lookup_generator(const E *input, const size_t *indices, size_t count, E *out) const;
  void weights(const size_t *indices, const E *scales, size_t count, E *out) const;
  E factored_evaluate(const E *terminal, const E *suffix, int suffix_size, const size_t *indices,
                      const E *scales, size_t count, const E *point) const;

private:
  void scalar_encode();
  void paired_prover_windows(const E *values, E *out) const;
  Poly sampled_corrections(const size_t *indices, const E *scales, size_t count) const;
  void contract_windows(const E *, const E *, DotProduct &, bool tiled) const;
};

} // namespace aug
