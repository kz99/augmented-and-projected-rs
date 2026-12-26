#pragma once
#include "elliptic_fft.hpp"

namespace ec_fft {
// Both codes keep canonical twiddles for folded queries. Native scales are
// only needed by the striped encoder and by the scalar reference transform.
struct Domain {
  Orbit orbit;
  EcTwiddles twiddles;

  Domain(int k, int n, int skip = 0, int parity_levels = 0)
      : orbit(std::countr_zero(unsigned(n)), std::countr_zero(unsigned(k)), skip, parity_levels,
              arithmetic().extension),
        twiddles(prepare_twiddles(orbit)) {}
  void finish_setup(bool keep_native) {
    std::vector<S>().swap(orbit.mult);
    std::vector<S>().swap(orbit.check);
    if (!keep_native)
      release_native();
  }
  void release_native() { decltype(orbit.tw)().swap(orbit.tw); }
};
} // namespace ec_fft
