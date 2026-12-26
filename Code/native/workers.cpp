#include "workers.hpp"

extern "C" void pcs_swap_settings(pcs_workers::Settings *value) {
  std::swap(pcs_workers::settings, *value);
}
extern "C" unsigned pcs_dispatch_count() { return pcs_workers::dispatches; }
extern "C" unsigned pcs_peak_workers() { return pcs_workers::peak_workers; }
