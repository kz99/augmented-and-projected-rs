#pragma once
#include "field.hpp"

inline uint64x2_t product_low(uint64x2_t a, uint64x2_t b) {
  return vreinterpretq_u64_p128(vmull_p64(vgetq_lane_u64(a, 0), vgetq_lane_u64(b, 0)));
}
// An unreduced dot product in the polynomial basis for the 128-bit field.
struct DotProduct {
  uint64x2_t lo{}, hi{}, mid{};
  void add(uint64x2_t a, uint64x2_t b) {
    lo = veorq_u64(lo, product_low(a, b));
    hi = veorq_u64(hi, vreinterpretq_u64_p128(
                           vmull_high_p64(vreinterpretq_p64_u64(a), vreinterpretq_p64_u64(b))));
    a = veorq_u64(a, vextq_u64(a, a, 1));
    b = veorq_u64(b, vextq_u64(b, b, 1));
    mid = veorq_u64(mid, product_low(a, b));
  }
  static DotProduct combine(DotProduct a, const DotProduct &b) {
    a.lo = veorq_u64(a.lo, b.lo);
    a.hi = veorq_u64(a.hi, b.hi);
    a.mid = veorq_u64(a.mid, b.mid);
    return a;
  }
  E value() const {
    auto c = veorq_u64(mid, veorq_u64(lo, hi));
    auto low = veorq_u64(lo, vextq_u64(vdupq_n_u64(0), c, 1));
    auto high = veorq_u64(hi, vextq_u64(c, vdupq_n_u64(0), 1));
    return reduce({E(vreinterpretq_p128_u64(low)), E(vreinterpretq_p128_u64(high))});
  }
};
inline uint64x2_t load_field(const E *a) {
  return vreinterpretq_u64_u8(vld1q_u8(reinterpret_cast<const uint8_t *>(a)));
}
