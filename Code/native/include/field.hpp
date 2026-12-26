#pragma once
#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using E = __uint128_t;
using Poly = std::vector<E>;

inline uint64x2_t field_lanes(E x) { return vreinterpretq_u64_p128(poly128_t(x)); }
inline E field_element(uint64x2_t x) { return E(vreinterpretq_p128_u64(x)); }

inline E carryless(uint64_t a, uint64_t b) { return E(vmull_p64(a, b)); }
struct Wide {
  E lo{}, hi{};
};
inline Wide product(E a, E b) {
  uint64_t x = a, y = a >> 64, z = b, w = b >> 64;
  E l = carryless(x, z), h = carryless(y, w);
  E m = carryless(x ^ y, z ^ w) ^ l ^ h;
  return {l ^ (m << 64), h ^ (m >> 64)};
}
inline E reduce(Wide a) {
  E h = a.hi ^ (a.hi >> 127) ^ (a.hi >> 126) ^ (a.hi >> 121);
  return a.lo ^ h ^ (h << 1) ^ (h << 2) ^ (h << 7);
}
inline E mul(E a, E b) { return reduce(product(a, b)); }
inline E power(E a, E n) {
  E v = 1;
  while (n) {
    if (n & 1)
      v = mul(v, a);
    a = mul(a, a);
    n >>= 1;
  }
  return v;
}
inline E inverse(E a) {
  assert(a);
  return power(a, ~E(1));
}
inline E horner(const Poly &p, E x) {
  E y = 0;
  for (auto i = p.rbegin(); i != p.rend(); ++i)
    y = mul(y, x) ^ *i;
  return y;
}
// Find one root of a squarefree polynomial split over E by absolute traces.
inline void trim(Poly &p) {
  while (!p.empty() && !p.back())
    p.pop_back();
}
inline Poly monic(Poly p) {
  trim(p);
  if (!p.empty() && p.back() != 1) {
    auto u = inverse(p.back());
    for (E &x : p)
      x = mul(x, u);
  }
  return p;
}
inline Poly rem(Poly a, const Poly &b) {
  assert(b.size() && b.back() == 1);
  while (a.size() >= b.size()) {
    auto off = a.size() - b.size();
    E c = a.back();
    for (size_t j = 0; j < b.size(); ++j)
      a[off + j] ^= mul(c, b[j]);
    trim(a);
  }
  return a;
}
inline E split_root(Poly f) {
  for (int bit = 0; f.size() > 2 && bit < 128; ++bit) {
    Poly p{0, E(1) << bit}, tr(f.size() - 1);
    for (int it = 0; it < 128; ++it) {
      for (size_t j = 0; j < p.size(); ++j)
        tr[j] ^= p[j];
      Poly sq(2 * p.size());
      for (size_t j = 0; j < p.size(); ++j)
        sq[2 * j] = mul(p[j], p[j]);
      trim(sq);
      p = rem(sq, f);
    }
    Poly a = f, b = monic(tr);
    while (!b.empty()) {
      auto r = monic(rem(a, b));
      a = std::move(b);
      b = std::move(r);
    }
    if (a.size() > 1 && a.size() < f.size())
      f = a;
  }
  assert(f.size() == 2);
  return f[0];
}
struct LinearMap {
  static std::array<E, 128> inverse_map(const std::array<E, 128> &cols) {
    std::array<E, 128> image{}, pre{}, inv{};
    for (int i = 0; i < 128; ++i) {
      E x = cols[i], y = E(1) << i;
      for (int j = 127; j >= 0; --j)
        if ((x >> j) & 1) {
          if (!image[j]) {
            image[j] = x;
            pre[j] = y;
            break;
          }
          x ^= image[j];
          y ^= pre[j];
        }
    }
    for (int i = 0; i < 128; ++i) {
      E x = E(1) << i, y = 0;
      for (int j = 127; j >= 0; --j)
        if ((x >> j) & 1) {
          assert(image[j]);
          x ^= image[j];
          y ^= pre[j];
        }
      assert(!x);
      inv[i] = y;
    }
    return inv;
  }
  std::array<std::array<E, 256>, 16> bytes{};
  void init(const std::array<E, 128> &cols) {
    for (int j = 0; j < 16; ++j)
      for (unsigned v = 1; v < 256; ++v)
        bytes[j][v] = bytes[j][v & (v - 1)] ^ cols[8 * j + std::countr_zero(v)];
  }
  E operator()(E x) const {
    E y = 0;
    for (int j = 0; j < 16; ++j) {
      y ^= bytes[j][uint8_t(x)];
      x >>= 8;
    }
    return y;
  }
};
struct Field {
  E xi, alpha;
  Field() {
    Poly f(17);
    for (int i : {0, 1, 3, 6, 7, 11, 12, 13, 16})
      f[i] = 1;
    xi = split_root(f);
    Poly g(9);
    g[0] = xi;
    g[1] = g[3] = g[8] = 1;
    alpha = split_root(g);
    assert(horner(f, xi) == 0 && horner(g, alpha) == 0);
    assert(power(alpha, ~E(0)) == 1);
    for (uint64_t p : {3ULL, 5ULL, 17ULL, 257ULL, 641ULL, 65537ULL, 6700417ULL,
                       274177ULL, 67280421310721ULL})
      assert(power(alpha, (~E(0)) / p) != 1);
  }
};
