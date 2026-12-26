"""Appendix A.1 certificates for A = k + h. All logs are in base two.

The grid uses one bound valid for every larger supported power of two.
We scale log probabilities by UNIT/n and log list sizes by UNIT.
The introductory example instead uses the specified integer cutoffs and tilt.
"""
from fractions import Fraction
from math import comb

from ..paper.finite import LOG as UNIT, ceildiv, upper

TERM = 170
BITS = 128


def entropy(a, z=0):
    """Upper bound for UNIT * (1-z) H((a-z)/(1-z)), arguments scaled by UNIT."""
    assert 0 <= z < a < UNIT
    return ceildiv((a-z)*upper(UNIT-z, a-z) + (UNIT-a)*upper(UNIT-z, UNIT-a), UNIT)


def tilt_bound(base, terms, fixed=None):
    """Minimize (base + sum max(i0 + t*g0, ij + t*gj)) / t for t = lambda/n.

    With x = z/n and a = A/n, write i(x) = (1-x) H((a-x)/(1-x))
    and g(x) = log((1-x)/(a-x)). Then i' = -g and g/g' decreases:
    up to a positive constant g/g' is y*ln(y)/(y-1)^2 for y = 2^g > 1.
    Thus i + t*g has no interior maximum. Upper bounds at the endpoints
    suffice, also for the discrete binomial I(z) <= 2^(n*i(x)).

    The upper envelope changes slope only at the pairwise crossings.
    Between crossings the objective is slope + intercept/t. Stop at the
    first nonpositive intercept. Infinite tilt is the product-of-G test.
    """
    if fixed is not None:
        p, q = fixed.numerator, fixed.denominator
        return ceildiv(q*base + sum(max(i*q + g*p, j*q + h*p)
                                   for i, g, j, h in terms), p)
    intercept = base + sum(i for i, _, _, _ in terms)
    if intercept <= 0:
        return 0
    slope = sum(g for _, g, _, _ in terms)
    # A zero drop corresponds to switching slopes at t = 0.
    assert all(i >= j and g <= h for i, g, j, h in terms)
    crossings = sorted((Fraction(i-j, h-g), i-j, h-g) for i, g, j, h in terms if h > g)
    for _, drop, gain in crossings:
        if intercept <= drop:
            return slope + ceildiv(intercept * gain, drop)
        intercept -= drop
        slope += gain
    return slope


def certificate(n, k, h, d, w, *, example=False):
    """Certify one grid row or the finite example using its stated parameters.

    Here h is the check count, d the spacing and w the window width.
    A is the agreement count. The output records each rank cutoff and
    the scaled list bound for each dimension before rounding.
    """
    assert n >= 4096 and UNIT % n == 0 and h*d <= n and k+h < n
    unit = UNIT // n
    A = k+h
    a = A*unit
    limit = w-d+1
    assert 1 < limit and 2*limit-1 < 1024
    if example:
        assert (n, k, h, d, w) == (65536, 16384, 851, 77, 306)
        assert comb(n, A) < 1 << 54467
        log_b = 54467 * unit
        tilt = Fraction(12000, n)
    else:
        assert n == 4096 and h*d == n and UNIT % (n*d) == 0
        log_b = entropy(a)
        tilt = None

    def rank(j):
        # Uniform grid lower bound on R_j/n, or the exact example rank.
        if example:
            return (h*j - j*(k-1)//d)*unit
        return (h*unit - k*unit//d)*j

    # If r = k+1, the high-dimensional event is empty. When k increases
    # beyond the cutoff, this same inequality applies at r = limit.
    log_m = log_b + BITS*(UNIT-a)
    assert log_m + limit*log_b - BITS*rank(limit) <= -TERM*unit
    zero_cost = (log_b if a <= UNIT//2 else UNIT) + (TERM+1)*unit
    zeros = []
    for j in range(1, limit):
        if example:
            s = A-j+ceildiv(54468+TERM-BITS*(rank(j)//unit), BITS*j)
            z = (s-1)*unit
        else:
            # For actual length N choose Z_j = min(A_N-j, floor(N*z/UNIT)).
            # At the first cap U_j vanishes. Otherwise s_j/N > z/UNIT.
            z = a + ceildiv(zero_cost - BITS*rank(j), BITS*j)
            assert zero_cost + BITS*(j*(a-z) - rank(j)) <= 0
        assert 0 <= z < a
        zeros.append(z)
    if example:
        for j, z in enumerate(zeros, 1):
            s = z//unit + 1
            assert 1 <= s <= A-j+1
            assert -TERM-BITS*j < 54468 + BITS*(j*(A-s-j) - rank(j)//unit) <= -TERM

    def g(z):
        return upper(UNIT-z, a-z)

    terms, bounds = [], []
    total = 0
    for ell, z in enumerate(zeros, 1):
        total += g(z)
        if ell > 1:
            terms.append((entropy(a), g(0), entropy(a, z), g(z)))
        base = (log_m + log_b + ceildiv(zeros[0]*upper(ell, 1), UNIT)
                - BITS*rank(ell) + TERM*unit)
        needed = g(zeros[0]) + tilt_bound(base, terms, tilt)
        bounds.append(min(total, needed))
    bits = ceildiv(max(bounds), UNIT)
    return dict(n=n, k=k, h=h, spacing=d, width=w, A=A, r=min(limit, k+1),
                list_bits=bits, unit=UNIT,
                uniform=not example, dimension_limit=limit,
                Z_scaled=zeros, Z=[min(A-j, z//unit) for j, z in
                                  enumerate(zeros[:min(k, limit-1)], 1)],
                required_bits_scaled=bounds, term_bits=TERM)
