// Cross-check both representations and the projected encoder's early stop.
// Compile this file on its own to ensure that the public header is self-contained.
#include "transpose_fft.hpp"
#include "folded_fft.hpp"

template <int Rows, int Stop> static void check(const Orbit &orbit, int length, int skip) {
  const int n = orbit.n >> skip;
  const auto tw = ec_fft::prepare_twiddles(orbit);
  Poly input(length * Rows), native(input.size()), expected(n * Rows);
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = (E(0x9e3779b97f4a7c15ULL) * (i + 17) << 62) ^ (i + 1);
    native[i] = arithmetic().extension.from_canonical(input[i]);
  }
  for (int row = 0; row < Rows; ++row) {
    Poly a(length), b(n);
    for (int i = 0; i < length; ++i)
      a[i] = native[i * Rows + row];
    ec_fft::elliptic_fft(orbit, skip, a, b);
    for (int i = 0; i < n; ++i)
      expected[i * Rows + row] = arithmetic().extension.to_canonical(b[i]);
  }

  Poly full(n * Rows), striped(n * Rows);
  for (int base = 0; base < n; base += length) {
    ec_fft::transform_coset<Rows>(tw, skip, input.data(), full.data() + base * Rows, length, base,
                                  Rows);
    E *dst = striped.data() + base * Rows;
    ec_fft::transform_coset<Rows, Stop>(orbit.tw, skip, native.data(), dst, length, base, Rows);
    for (int offset = 0; offset < length; offset += Stop) {
      E *leaf = dst + offset * Rows;
      ec_fft::transform_coset<Rows>(orbit.tw, skip, leaf, leaf, Stop, base + offset, Rows);
    }
  }
  assert(full == expected);
  for (size_t i = 0; i < full.size(); ++i)
    assert(arithmetic().extension.to_canonical(striped[i]) == full[i]);
}

// Check the adjoint identity with both children, either missing child,
// and accumulation into an existing destination.
template <bool Lower, bool Upper, bool Accumulate> static void check_transpose() {
  const E t = (E(93) << 90) ^ 7, a = (E(23) << 80) ^ 2, b = (E(17) << 67) ^ 13;
  const E x = (E(61) << 82) ^ 5, y = (E(35) << 65) ^ 11;
  const E low = a ^ mul(t, b), high = low ^ b;
  const E expected = (Lower ? mul(low, x) : 0) ^ (Upper ? mul(high, y) : 0);
  E src[2] = {x, y}, dst[2] = {17, 53};
  ec_fft::transpose_block<Lower, Upper, Accumulate>(src, dst, 1, 1, CanonicalScale(t));
  if constexpr (Accumulate) {
    dst[0] ^= 17;
    dst[1] ^= 53;
  }
  assert((mul(a, dst[0]) ^ mul(b, dst[1])) == expected);
  if constexpr (!Accumulate) {
    ec_fft::transpose_block<Lower, Upper>(src, src, 1, 1, CanonicalScale(t));
    assert(src[0] == dst[0] && src[1] == dst[1]);
  }
}

// Compare the shared lifted transform with a fully materialized input.
// This checks the order of challenges as well as the physical tile layout.
static void check_folded(const Orbit &orbit, int levels) {
  const int n = orbit.n, k = 1024, suffix = 1 << levels;
  Poly point(levels), terminal(k / suffix), eq(suffix, 1), full(k), expected(n);
  for (int i = 0; i < levels; ++i)
    point[i] = (E(i + 3) << 83) ^ (i + 17);
  for (int i = 0; i < k / suffix; ++i)
    terminal[i] = (E(i + 19) << 69) ^ (i + 111);
  for (int j = 0; j < suffix; ++j)
    for (int i = 0; i < levels; ++i)
      eq[j] = mul(eq[j], point[i] ^ E(1 - ((j >> (levels - 1 - i)) & 1)));
  for (int j = 0; j < k; ++j)
    full[j] = mul(terminal[j / suffix], eq[j % suffix]);
  const auto tw = ec_fft::prepare_twiddles(orbit);
  for (int base = 0; base < n; base += k)
    ec_fft::transform_coset<1>(tw, 0, full.data(), expected.data() + base, k, base, 1);
  ec_fft::FoldedFFT fft(tw, terminal, point);
  Poly dense, tiled;
  fft.expand_all(n, dense, false);
  assert(dense == expected);
  fft.expand_all(n, dense, false, eq.data());
  assert(dense == expected);
  fft.expand_all(n, tiled, true);
  for (int i = 0; i < n; ++i)
    assert(tiled[(i % (n / 16)) * 16 + reversed(i / (n / 16), 4)] == expected[i]);
  auto index = [&](size_t q, int t) { return int((q * 111 + t * 17) % (k + 12)); };
  fft.evaluate_at_indices(n, 27, 13, index, [&](size_t q, auto at) {
    for (int t = 0; t < 13; ++t) {
      const int i = index(q, t);
      assert(field_element(at(i)) == expected[i]);
    }
  });
}

static void check_field_maps() {
  const auto &ext = arithmetic().extension;
  for (int i = 0; i < 128; ++i) {
    const E x = E(1) << i, y = (E(13) << 78) ^ 39;
    assert(ext.from_canonical(ext.to_canonical(x)) == x);
    assert(ext.to_canonical(ext.from_canonical(x)) == x);
    DotProduct dot;
    dot.add(load_field(&x), load_field(&y));
    assert(ext.to_canonical(ext.finish(dot)) == mul(ext.to_canonical(x), ext.to_canonical(y)));
  }
}

int main() {
  check_field_maps();
  check_transpose<true, true, true>();
  check_transpose<true, true, false>();
  check_transpose<false, true, true>();
  check_transpose<false, true, false>();
  check_transpose<true, false, true>();
  check_transpose<true, false, false>();
  const Orbit orbit(12, 10, 0, 0, arithmetic().extension);
  for (int levels : {0, 4, 8})
    check_folded(orbit, levels);
  check<1, 4>(orbit, 256, 0);
  // Partial transforms with an odd number of levels have one final butterfly.
  for (int k : {256, 512, 1024}) {
    check<16, 16>(orbit, k, 0);
    check<16, 64>(orbit, k, 0);
  }
  check<16, 64>(orbit, 256, 1);
}
