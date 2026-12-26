#pragma once
#include "workers.hpp"
#include "field_extension.hpp"
#include <array>
#include <cstdlib>

// Fixed GF(2^32) scalars embedded in the native GF(2^64) field representation.
using S = uint64_t;
static S prod(S a, S b) { return NativeExtension::jmul(a, b); }
static S sq(S a) { return prod(a, a); }
static S pow32(S a, uint64_t e) {
  S r = 1;
  while (e) {
    if (e & 1)
      r = prod(r, a);
    a = sq(a);
    e >>= 1;
  }
  return r;
}
static S inv(S a) {
  assert(a);
  return pow32(a, 0xfffffffeULL);
}
static S sqrt32(S a) {
  for (int it = 1; it < 32; ++it)
    a = sq(a);
  return a;
}
struct Point {
  S x, y;
  bool operator==(const Point &) const = default;
};
static Point twice(Point p, S a) {
  S slope = p.x ^ prod(p.y, inv(p.x)), x = sq(slope) ^ slope ^ a;
  return {x, sq(p.x) ^ prod(slope ^ 1, x)};
}
static Point add(Point p, Point q, S a) {
  S slope = prod(p.y ^ q.y, inv(p.x ^ q.x));
  S x = sq(slope) ^ slope ^ p.x ^ q.x ^ a;
  return {x, prod(slope, p.x ^ x) ^ x ^ p.y};
}
static int reversed(unsigned i, int bits) {
  return __builtin_bitreverse32(i) >> (32 - bits);
}
struct SmallScale {
  S scalar = 0, pre = 0;
  SmallScale() = default;
  explicit SmallScale(S a) : scalar(a), pre(J64Field::precondition(a)) {}
  inline uint8x16_t apply(uint8x16_t raw) const {
    auto x = vreinterpretq_u64_u8(raw);
    auto q = J64Field::mul_highs(x, vdupq_n_u64(pre));
    return vreinterpretq_u8_u64(
        veorq_u64(J64Field::mul_lows(x, vdupq_n_u64(scalar)),
                  J64Field::mul_lows(q, vdupq_n_u64(J64Field::modulus))));
  }
};

// The application supplies batches of nonzero elements of the GF(2^32)
// subfield. One inversion and a pair of prefix sweeps suffice per batch.
constexpr int orbit_batch = 256;

static void invert_orbit_batch(std::array<S, orbit_batch> &factors, int length) {
  std::array<S, orbit_batch> prefix;
  S total = 1;
  for (int i = 0; i < length; ++i) {
    assert(factors[i] != 0);
    prefix[i] = total;
    total = prod(total, factors[i]);
  }
  S inverse = inv(total);
  for (int i = length - 1; i >= 0; --i) {
    const S denominator = factors[i];
    factors[i] = prod(inverse, prefix[i]);
    inverse = prod(inverse, denominator);
  }
}

static void batch_orbit_x(Point p, Point generator, S curve_a, std::vector<S> &x) {
  const int n = x.size();
  const int width = std::min(n, orbit_batch);
  std::array<Point, orbit_batch> babies;
  babies[0] = p;
  x[0] = p.x;
  for (int i = 1; i < width; ++i) {
    babies[i] = add(babies[i - 1], generator, curve_a);
    x[i] = babies[i].x;
  }
  if (n == width)
    return;

  Point step = generator;
  for (int size = width; size > 1; size /= 2)
    step = twice(step, curve_a);
  Point giant = step;
  std::array<S, orbit_batch> denominators;
  for (int base = width; base < n; base += width) {
    for (int i = 0; i < width; ++i)
      denominators[i] = babies[i].x ^ giant.x;
    invert_orbit_batch(denominators, width);
    for (int i = 0; i < width; ++i) {
      const S slope = prod(babies[i].y ^ giant.y, denominators[i]);
      x[base + i] = sq(slope) ^ slope ^ babies[i].x ^ giant.x ^ curve_a;
    }
    if (base + width < n)
      giant = base == width ? twice(step, curve_a) : add(giant, step, curve_a);
  }
}

class OrbitFrobenius {
  std::array<std::array<S, 256>, 8> bytes{};

public:
  explicit OrbitFrobenius(int power) {
    for (int i = 0; i < 8; ++i) {
      std::array<S, 8> columns{};
      for (int basis = 0; basis < 8; ++basis)
        columns[basis] = pow32(S{1} << (i * 8 + basis), uint64_t{1} << power);
      for (unsigned shifted = 1; shifted < 256; ++shifted)
        bytes[i][shifted] = bytes[i][shifted & (shifted - 1)] ^ columns[std::countr_zero(shifted)];
    }
  }

  S apply(S value) const {
    S result = 0;
    for (const auto &table : bytes) {
      result ^= table[uint8_t(value)];
      value >>= 8;
    }
    return result;
  }
};

struct Orbit {
  int e, n;
  std::vector<std::vector<SmallScale>> tw;
  std::vector<S> den, check, mult;
  const SmallScale &twiddle(int level, int pos) const { return tw[level][pos]; }

  Orbit(int e, int message_log, int skip, int parity_log, const NativeExtension &ext)
      : e(e), n(1 << e), tw(e), den(n), check(n), mult(n) {
    std::vector<std::vector<S>> x(e);
    std::vector<S> u(e);
    Poly f(33);
    for (int i : {0, 2, 3, 7, 32})
      f[i] = 1;
    E t = split_root(f);
    assert(horner(f, t) == 0);
    const E native = ext.from_canonical(t);
    assert((native >> 64) == 0);
    const S native_t = S(native);
    auto embed = [&](uint32_t a) {
      S sum = 0, v = 1;
      for (int i = 0; i < 32; ++i) {
        if (a & (uint32_t(1) << i))
          sum ^= v;
        v = prod(v, native_t);
      }
      return sum;
    };
    S a = embed(0x84e5d250), b = embed(0x9524);
    Point p{embed(0x02000000), 0};
    assert((sq(p.y) ^ prod(p.x, p.y)) ==
           (prod(sq(p.x), p.x) ^ prod(a, sq(p.x)) ^ b));
    Point gen = p;
    for (int i = 0; i < 32 - e; ++i)
      gen = twice(gen, a);
    Point torsion = gen;
    for (int i = 1; i < e; ++i)
      torsion = twice(torsion, a);
    assert(torsion.x == 0 && sq(torsion.y) == b);
    x[0].resize(n);
    const bool batch = pcs_workers::settings.batch_orbit;
    const bool compare = pcs_workers::settings.compare_orbit;
    if (batch)
      batch_orbit_x(p, gen, a, x[0]);
    if (!batch || compare) {
      Point cur = p;
      for (int i = 0; i < n; ++i) {
        if (batch && x[0][i] != cur.x)
          std::abort();
        x[0][i] = cur.x;
        cur = add(cur, gen, a);
      }
      assert(cur == p);
    }
    for (int i = 0; i < e; ++i) {
      int half = n >> (i + 1);
      S c = sqrt32(b);
      u[i] = sqrt32(c);
      tw[i].resize(half);
      if (i + 1 < e)
        x[i + 1].resize(half);
      std::array<S, orbit_batch> denominators;
      for (int start = 0; start < half; start += orbit_batch) {
        const int length = std::min(orbit_batch, half - start);
        if (batch) {
          for (int j = 0; j < length; ++j)
            denominators[j] = x[i][start + j] ^ u[i];
          invert_orbit_batch(denominators, length);
        }
        for (int j = 0; j < length; ++j) {
          const int t = start + j;
          S z = x[i][t], peer = x[i][t + half];
          assert(prod(z, peer) == c);
          S inverse = batch ? denominators[j] : inv(z ^ u[i]);
          if (batch && compare && inverse != inv(z ^ u[i]))
            std::abort();
          S theta = prod(u[i], inverse);
          assert(prod(theta ^ 1, peer ^ u[i]) == u[i]);
          tw[i][half == 1 ? 0 : reversed(t, e - i - 1)] = SmallScale(theta);
          if (i + 1 < e)
            x[i + 1][t] = z ^ peer;
        }
      }
      b = c;
    }
    const int levels = std::max(message_log, skip + parity_log);
    const bool fast_scales = pcs_workers::settings.fast_scales;
    if (fast_scales) {
      const OrbitFrobenius frobenius(parity_log);
      for (int t = 0; t < n; ++t) {
        S d = 1, message_den = 1, parity_den = 1, common = 1;
        int at = reversed(t, e);
        for (int i = 0; i < levels; ++i) {
          const auto &level = x[i];
          const S z = level[t & (level.size() - 1)], factor = prod(d, z ^ u[i]);
          const bool message_factor = i < message_log;
          const bool check_factor = i >= skip && i < skip + parity_log;
          if (message_factor && check_factor)
            common = prod(common, factor);
          else if (message_factor)
            message_den = prod(message_den, factor);
          else if (check_factor)
            parity_den = prod(parity_den, factor);
          d = prod(z, sq(d));
        }
        message_den = prod(message_den, common);
        parity_den = prod(parity_den, common);
        den[at] = message_den;
        check[at] = parity_den;
        mult[at] = prod(frobenius.apply(x[0][t] ^ p.x), message_den);
        assert(message_den && parity_den);
      }
    }
    if (!fast_scales || compare) {
      for (int t = 0; t < n; ++t) {
        S d = 1, message_den = 1, parity_den = 1;
        int at = reversed(t, e);
        for (int i = 0; i < levels; ++i) {
          S z = x[i][t % int(x[i].size())], factor = prod(d, z ^ u[i]);
          if (i < message_log)
            message_den = prod(message_den, factor);
          if (i >= skip && i < skip + parity_log)
            parity_den = prod(parity_den, factor);
          d = prod(z, sq(d));
        }
        const S message_scale = prod(pow32(x[0][t] ^ p.x, 1 << parity_log), message_den);
        if (fast_scales &&
            (den[at] != message_den || check[at] != parity_den || mult[at] != message_scale))
          std::abort();
        den[at] = message_den;
        check[at] = parity_den;
        mult[at] = message_scale;
        assert(message_den && parity_den);
      }
    }
  }
};
