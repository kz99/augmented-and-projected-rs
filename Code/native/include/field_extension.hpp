#pragma once
#include "field_ops.hpp"
#include "dot_product.hpp"

// GF(2^64) in the power basis of theta, where xi = theta^4 + theta^3 + theta^2.
struct J64Field {
  E theta;
  static constexpr uint64_t modulus = 0x001dcb0a0df28addULL;

  explicit J64Field(const Field &f) {
    Poly poly{f.xi, 0, 1, 1, 1};
    theta = split_root(poly);
    assert(horner(poly, theta) == 0 && power(theta, E(1) << 64) == theta);
    assert(power(theta, E(1) << 32) != theta &&
           power(f.alpha, E(1) << 64) != f.alpha);
  }
  static uint64_t reduce(uint64x2_t v) {
    constexpr uint64_t mu = 0x001dca5b46c881caULL;
    auto hi = vgetq_lane_u64(v, 1);
    auto quotient = hi ^ uint64_t(carryless(hi, mu) >> 64);
    return vgetq_lane_u64(v, 0) ^ uint64_t(carryless(quotient, modulus));
  }

  // The high half of x * precondition(a) is the quotient of x * a by
  // the modulus. This lets a fixed multiplier act on both limbs in parallel.
  static uint64_t precondition(uint64_t a) {
    constexpr E mod = (E(1) << 64) | modulus;
    E value = E(a) << 64;
    uint64_t pre = 0;
    for (int j = 63; j >= 0; --j) {
      if ((value >> (64 + j)) & 1) {
        pre ^= uint64_t(1) << j;
        value ^= mod << j;
      }
    }
    return pre;
  }
  static uint64x2_t mul_highs(uint64x2_t a, uint64x2_t b) {
    auto lo = vreinterpretq_u64_p128(
        vmull_p64(vgetq_lane_u64(a, 0), vgetq_lane_u64(b, 0)));
    auto hi = vreinterpretq_u64_p128(
        vmull_high_p64(vreinterpretq_p64_u64(a), vreinterpretq_p64_u64(b)));
    return vuzp2q_u64(lo, hi);
  }
  static uint64x2_t mul_lows(uint64x2_t a, uint64x2_t b) {
    auto lo = vreinterpretq_u64_p128(
        vmull_p64(vgetq_lane_u64(a, 0), vgetq_lane_u64(b, 0)));
    auto hi = vreinterpretq_u64_p128(
        vmull_high_p64(vreinterpretq_p64_u64(a), vreinterpretq_p64_u64(b)));
    return vuzp1q_u64(lo, hi);
  }
};

// A native word represents x + alpha*y for two 64-bit limbs. The columns
// below are the canonical values of theta^i and alpha*theta^i respectively.
struct NativeExtension {
  uint64_t u, v; // alpha^2 = u + alpha*v
  LinearMap to_canonical, from_canonical;
  NativeExtension(const Field &f, const J64Field &j) {
    std::array<E, 128> columns{};
    E basis = 1;
    for (int i = 0; i < 64; ++i) {
      columns[i] = basis;
      columns[i + 64] = mul(basis, f.alpha);
      basis = mul(basis, j.theta);
    }
    to_canonical.init(columns);
    from_canonical.init(LinearMap::inverse_map(columns));
    const E relation = from_canonical(mul(f.alpha, f.alpha));
    u = uint64_t(relation);
    v = uint64_t(relation >> 64);
  }
  static uint64_t jmul(uint64_t a, uint64_t b) {
    return J64Field::reduce(vreinterpretq_u64_p128(vmull_p64(a, b)));
  }
  E finish(const DotProduct &s) const {
    uint64_t lo = J64Field::reduce(s.lo), hi = J64Field::reduce(s.hi);
    uint64_t cross = J64Field::reduce(s.mid) ^ lo ^ hi;
    return E(lo ^ jmul(hi, u)) | (E(cross ^ jmul(hi, v)) << 64);
  }
};
