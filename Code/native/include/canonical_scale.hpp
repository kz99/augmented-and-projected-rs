#include "workers.hpp"
#pragma once

#include <memory>

#include "field_ops.hpp"

// Multiplication by b is linear over the polynomial-basis limbs of a.
// Precompute b and x^64 b mod (x^128 + x^7 + x^2 + x + 1), then each
// butterfly forms a_low * b + a_high * (x^64 b mod p). The combined
// degree-190 product reduces with just one additional PMULL.
struct CanonicalScale {
  uint64x2_t low, high;

  explicit CanonicalScale(E scalar) {
    const E shifted = (scalar << 64) ^ carryless(scalar >> 64, 0x87);
    low = {uint64_t(scalar), uint64_t(shifted)};
    high = {uint64_t(scalar >> 64), uint64_t(shifted >> 64)};
  }

  struct Product {
    uint64x2_t low, high;
  };

  inline Product unreduced(uint64x2_t value) const {
    const auto product = [&](uint64x2_t coefficients) {
      const auto a = vreinterpretq_u64_p128(
          vmull_p64(vgetq_lane_u64(value, 0), vgetq_lane_u64(coefficients, 0)));
      const auto b = vreinterpretq_u64_p128(
          vmull_high_p64(vreinterpretq_p64_u64(value), vreinterpretq_p64_u64(coefficients)));
      return veorq_u64(a, b);
    };
    return {product(low), product(high)};
  }

  static inline uint64x2_t reduce(Product value) {
    const auto carry = vreinterpretq_u64_p128(vmull_high_p64(
        vreinterpretq_p64_u64(value.high), vreinterpretq_p64_u64(vdupq_n_u64(0x87))));
    const auto raised = vextq_u64(vdupq_n_u64(0), value.high, 1);
#if defined(__ARM_FEATURE_SHA3)
    return veor3q_u64(value.low, raised, carry);
#else
    return veorq_u64(veorq_u64(value.low, raised), carry);
#endif
  }

  static inline uint64x2_t reduce_sum(Product a, Product b) {
    return reduce({veorq_u64(a.low, b.low), veorq_u64(a.high, b.high)});
  }

  inline uint64x2_t apply(uint64x2_t value) const { return reduce(unreduced(value)); }
};
