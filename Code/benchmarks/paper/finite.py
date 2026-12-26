"""Finite projected RS certificates, using the paper's B_m recursion.

Only the search for X,Y uses floating point. Each reported upper bound is
recomputed with rational X,Y, integer polynomials and directed logarithms.
All B_m and T values are scaled by UNIT. X is stored as x/S times q/2.
"""
from functools import lru_cache
from math import comb, log2

UNIT = 1 << 38
LOG = 1 << 44
SHIFT = 36
S = 1 << SHIFT


def ceildiv(a, b):
    return -(-a // b)


@lru_cache(50000)
def lower(a, b=1):
    """Lower bound for LOG * log2(a/b) by downward-rounded binary squaring."""
    assert min(a, b) > 0
    e = a.bit_length() - b.bit_length()
    a <<= max(-e, 0)
    b <<= max(e, 0)
    if a < b:
        a *= 2
        e -= 1
    scale = 1 << 112
    x = scale * a // b
    assert scale <= x < 2 * scale
    for _ in range(LOG.bit_length() - 1):
        x = x * x // scale
        e *= 2
        if x >= 2 * scale:
            x //= 2
            e += 1
    return e


def upper(a, b):
    return -lower(b, a)


@lru_cache(None)
def shapes(p, d):
    """Return (a,t,M_{a,t}) from the pruning argument."""
    terms = []
    for a in range(1, d + 1):
        start = p - 1 if a == d else a
        for t in range(start, (p - 1) * a // d + 1):
            num, den = p, t + 1
            for i in range(a):
                z = min(1 + (p - 1) * i // d, t + 1 - (a - i))
                num *= p - z
                den *= t + 1 - z
            terms.append((a, t, num // den))
    return terms


def outer(p, parts):
    """P(X,Y) = H(X) + D(X) G(Y)."""
    D = [1]
    for size in parts:
        D = [c + size * v for c, v in zip(D + [0], [0] + D)]
    H = [1] + [p * c + v for c, v in zip(D[1:], D[2:] + [0])]
    return D, H


def evaluate(coeffs, x):
    """Return S^degree times the polynomial evaluated at x/S."""
    total = 0
    for i, c in enumerate(reversed(coeffs)):
        total = total * x + (c << (SHIFT * i))
    return total


def choose_xy(D, H, coeffs, h, limit, base, b, offset, refine):
    """Select a trial pair. Optimize promising partitions more carefully."""
    def trial(z):
        x = 2**z
        P, R = (sum(c * x**i for i, c in enumerate(poly)) for poly in (D, H))
        if not refine:
            u = min(offset + log2(R / P) / coeffs[-1][0], b + z - base)
            G = sum(c * 2**(u * i) for i, c in coeffs)
            return (h + log2(R + P * G) - limit * (base + u)) / (b + z), base + u
        lo, hi = -base, min(16.0, z + b - base)
        for _ in range(30):
            u = (lo + hi) / 2
            G = Gy = 0.0
            for i, c in coeffs:
                v = c * 2**(u * i)
                G += v
                Gy += i * v
            if Gy < limit * (R / P + G):
                lo = u
            else:
                hi = u
        F = R + P * G
        Fx = sum(i * (v + c * G) * x**i for i, (c, v) in enumerate(zip(D, H)))
        return h + log2(F) - ((z + b) * Fx + (base + u) * Gy * P) / F, base + u

    if refine:
        lo, hi = -22.0, 10.0
        for _ in range(30):
            z = (lo + hi) / 2
            if trial(z)[0] > 0:
                lo = z
            else:
                hi = z
    else:
        lo, hi = -19.0, 8.0
        ratio = 0.6180339887498949
        a, c = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
        left, right = trial(a)[0], trial(c)[0]
        for _ in range(15):
            if left < right:
                hi, c, right = c, a, left
                a = hi - ratio * (hi - lo)
                left = trial(a)[0]
            else:
                lo, a, left = a, c, right
                c = lo + ratio * (hi - lo)
                right = trial(c)[0]
    z = (lo + hi) / 2
    x = round(S * 2**z)
    y = min(x << b, round(S * 2**trial(z)[1]))
    assert S < y <= x << b
    return x, y


def excess_bounds(n, k, width, bits=64):
    """Return the scaled upper bounds B_1 through B_{w+1}, indexed by m."""
    q = 1 << bits
    assert bits in (64, 128) and 1 < width < k < n <= q
    assert comb(width + 1, 2) < q
    b = bits - 1

    def cost(m, r):
        # log W/n without the term log P, in units of 1/LOG.
        return ceildiv((bits * r * (k + m - r - 1) + 161 + width) * LOG - lower(q - 1), n)

    def inner(p, d, y):
        # Exact G(y/S), with a common denominator for the entire sum.
        shift = b * d + SHIFT * (p - 1)
        num = sum((c * y**t) << (shift - b*a - SHIFT*t) for a, t, c in shapes(p, d))
        return num, 1 << shift

    @lru_cache(None)
    def dense(p, d):
        h = cost(p, d)
        base = b * d / (p - 1)
        poly = [1.0] + [0.0] * (p - 1)
        for a, t, c in shapes(p, d):
            poly[t] += c * 2**(b * (t * d / (p - 1) - a))
        lo, hi = max(-12.0, .05 - base), 8.0
        for _ in range(32):
            u = (lo + hi) / 2
            x = 2**u
            val = der = 0.0
            for c in reversed(poly):
                der = (der + val) * x
                val = val * x + c
            if (base + u) * der < (h / LOG + log2(val)) * val:
                lo = u
            else:
                hi = u
        y = round(S * 2**(base + u))
        num, den = inner(p, d, y)
        assert lower(y, S) > 0
        limit = ceildiv((h + upper(num + den, den)) * UNIT, lower(y, S))
        return limit, base, u, [(i, c) for i, c in enumerate(poly) if i and c]

    def joint(p, d, parts, refine):
        h = cost(sum(parts) + p, d + len(parts))
        limit, base, u, coeffs = dense(p, d)
        D, H = outer(p, parts)
        x, y = choose_xy(D, H, coeffs, h / LOG, limit / UNIT, base, b, u, refine)
        num, den = inner(p, d, y)
        top = evaluate(H, x) * den + evaluate(D, x) * num
        bot = den << (SHIFT * len(parts))
        # T <= limit + (log W/n - limit log Y)/log X. Clamp a negative
        # residual to zero before dividing by the lower bound on log X.
        residual = (h + upper(top, bot)) * UNIT - limit * lower(y, S)
        return limit + ceildiv(max(0, residual), b * LOG + lower(x, S))

    B = [0, 0]

    @lru_cache(None)
    def inside(total, count, cap):
        """Maximum sum of previously certified B_i over remaining parts."""
        if count == 1:
            assert 1 <= total <= cap
            return B[total]
        return max(B[i] + inside(total - i, count - 1, i)
                   for i in range(ceildiv(total, count), min(total - count + 1, cap) + 1))

    def search(p, d, fixed, total, count, cap, best):
        # At fixed sum, balancing two factors increases their product
        # coefficientwise. Thus balanced remaining sizes upper bound P.
        # Maximize the inner contribution separately, then refine if needed.
        small, extra = divmod(total, count)
        parts = fixed + (small + 1,) * extra + (small,) * (count - extra)
        inner_sum = sum(B[i] for i in fixed) + inside(total, count, cap)
        bound = joint(p, d, parts, False) + inner_sum
        if bound <= best:
            return best
        if count == 1 or total <= count + 1 or cap <= 2 or total >= cap * count - 1:
            # Here the sorted partition is unique.
            return max(best, min(bound, joint(p, d, parts, True) + inner_sum))
        for a in range(ceildiv(total, count), min(total - count + 1, cap) + 1):
            best = search(p, d, fixed + (a,), total - a, count - 1, a, best)
        return best

    for m in range(2, width + 2):
        best = max(dense(m, r)[0] for r in range(1, m))
        for r in range(2, m):
            for d in range(1, r):
                count = r - d
                for p in range(1 + ceildiv((m - 1) * d, r), m - count + 1):
                    best = search(p, d, (), m - p, count, m - p - count + 1, best)
        B.append(best)
    assert B[2] < UNIT
    return B


def minimum_agreement(bounds, scale):
    """Return the smallest strict agreement on a grid of size scale, then the least cap.

    PCS folds count coordinates (scale = n). The code tables count hundredths
    of a percent (scale = 10,000). In either case an exact tie is excluded.
    """
    agreement, cap = min((scale * (UNIT + bounds[m]) // (m * UNIT) + 1, m - 1)
                         for m in range(2, len(bounds)))
    step = (cap + 1) * UNIT
    assert (agreement - 1) * step <= scale * (UNIT + bounds[cap + 1]) < agreement * step
    return agreement, cap


def agreement(n, k, width, bits=64):
    """Minimize A, breaking ties in favor of the smallest list cap."""
    bounds = excess_bounds(n, k, width, bits)
    count, cap = minimum_agreement(bounds, n)
    return count, cap, bounds
