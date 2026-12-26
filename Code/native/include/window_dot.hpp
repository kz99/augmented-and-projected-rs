#pragma once
#include "dot_product.hpp"
#include <utility>

// Keep a single unreduced sum whether values come from a dense tile,
// a gather or evaluation at a single projected tap.
template <class Term> inline DotProduct window_dot(int width, Term term) {
  DotProduct dot{};
  for (int t = 0; t < width; ++t) {
    const auto [value, weight] = term(t);
    dot.add(value, weight);
  }
  return dot;
}
inline E contiguous_dot(const E *values, const E *weights, int width) {
  return window_dot(
             width,
             [&](int t) { return std::pair{load_field(values + t), load_field(weights + t)}; })
      .value();
}
