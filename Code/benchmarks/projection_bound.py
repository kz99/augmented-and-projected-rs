"""Check the updated paper's projected RS rows with recursive agreement counts.

The 128-bit projection control uses this integer certificate.
All probability comparisons use integer arithmetic. Floating point only
selects a positive rational evaluation point for a polynomial.

Finite refinement of Lemma 4.1 and Appendix B.1
------------------------------------------------
For m distinct projected words S and a center y define
  e(S) = sum_j max(|S_j(y)| - 1, 0).
Partition as in the proof of Lemma 4.1, using an affine basis of S. There
are r+1 parts of sizes p=(1,p_1,...,p_r) where r=affdim(S). Any transversal
is affinely independent. If h_j parts contain a word matching y at j, then
  e(S) = sum_i e(P_i) + C,     C = sum_j max(h_j - 1, 0).
We bound C for every such configuration. For r=1 the bound for pairs
controls every list on a line, since two coincidences force the whole line
to agree. The pair event also covers failure of injectivity.

For a fixed size profile p, translate by the distinguished singleton. Label
one representative from each of the other parts first, in increasing order
of part size. Their r independent preimages span U, on which projection is
injective. Label the remaining points by part. The ordered basis of U and
the other m-1-r preimages cost at most q^(r^2+r(m-1-r)) per U. There is
no permutation factor: the labels are our choice, and the part sizes specify
which remaining slots belong to which representative. A candidate tuple
must have the transversal independence property already before projection.

If C >= T, retain exactly T independent-within-coordinate equalities in
total. At a coordinate retaining a equalities with 0<a<r, choose a+1 parts
and one matching word from each. There are at most e_{a+1}(p) choices,
where e_i is the elementary symmetric polynomial. Retaining r equalities
forces the projection to annihilate all of U, so there is one choice.
The generating polynomial is P(X) = 1 + sum_{0<a<r} e_{a+1}(p) X^a + X^r.

For a fixed pattern the weight constraints cost at most
  q^(-T + sum_j min(a_j,J_j(U))).
Sum over loss thresholds as in Appendix B.1. Lemma 4.2 bounds the number of
spaces for specified losses s_j by 2 Delta q^(r(k-1)-sum_j s_j).
For r=w use s_j between 0 and a_j: replace coefficient a of P by (a+1)
times itself. For r<w the overlapping-block argument in (21) bounds the
sum by F=(r+1)((sqrt(q)+1)/(sqrt(q)-1))^n, with P unchanged. Take F=1
when r=w. Thus for any x>0,
  Pr[there is a witness with profile p and C >= T]
      <= 2 Delta F q^(r(k+m-2)-T) P(x)^n x^(-T).
Here Delta is the Grassmannian degree from Appendix D. Write u=k-r and
bound (ru)!/(u!)^r by r^(ru) in its formula, retaining the denominator
product_i binom(u+i,i). The integer threshold T makes this probability
at most 2^(-EVENT_BITS). At r=1 the same count for m=2 uses all nonzero
parent differences, including those projecting to zero.

On the simultaneous good event define E(m,r) to bound e(S) on lists of
size m and affine dimension at most r. For each exact rank d<=r maximize
T-1+sum_i E(p_i,d), since every part lies in the same affine span.
Only consider lists all of whose members have at least
A agreements. If the all-singleton profile in dimension r already gives
T-1 < (r+1)A-n, no such list can have dimension >=r: its affine basis
would contain r+1 affinely independent members. Stop once the largest
remaining bound is less than mA-n, giving L=m-1.
Every size and profile used in the bound is covered by the union bound.

The same L holds for extensions and interleavings. For L+1 distinct words
choose a random base-field linear functional on the column alphabet. The
chance of any collision is at most binom(L+1,2)/q<1. Some functional keeps
all words distinct and preserves every agreement with the center.
"""
from functools import lru_cache
from math import comb, log2

BITS = 64
EVENT_BITS = 182
PRECISION = 38
UNIT = 1 << PRECISION


def log_lower(num, den=1):
    """Lower bound on 2^PRECISION times log2(num/den) by repeated squaring."""
    exponent = num.bit_length() - den.bit_length()
    if exponent < 0:
        num <<= -exponent
    else:
        den <<= exponent
    if num < den:
        num *= 2
        exponent -= 1
    scale = 1 << 112
    mantissa = (num * scale) // den
    assert scale <= mantissa < 2 * scale
    for _ in range(PRECISION):
        mantissa = mantissa * mantissa // scale
        exponent *= 2
        if mantissa >= 2 * scale:
            mantissa //= 2
            exponent += 1
    return exponent


def log_upper(num, den=1):
    return -log_lower(den, num)


@lru_cache(None)
def degree_bound(k, r):
    u = k - r
    return r*u*log_upper(r) - sum(log_lower(comb(u+i, i)) for i in range(r))


@lru_cache(None)
def partitions(total, minimum=1):
    if total == 0:
        return [()]
    return [(p,) + tail for p in range(minimum, total + 1)
            for tail in partitions(total - p, p)]


@lru_cache(None)
def polynomial(sizes, overlap):
    symmetric = [1]
    for size in sizes:
        symmetric = [c + size*d for c, d in zip(symmetric + [0], [0] + symmetric)]
    coeffs = [1] + symmetric[2:-1] + [1]
    if not overlap:
        coeffs = [(j + 1) * c for j, c in enumerate(coeffs)]
    return coeffs


def propose_point(coeffs, overhead, bits=BITS):
    # Minimize (overhead + log2(P(x))) / log2(q*x) by bisection.
    lo, hi = -29., 12.
    for _ in range(34):
        u = (lo + hi) / 2
        x = 2**u
        val = deriv = 0.
        for c in reversed(coeffs):
            deriv = (deriv + val) * x
            val = val * x + c
        if (bits + u) * deriv < (overhead + log2(val)) * val:
            lo = u
        else:
            hi = u
    den = 1 << 32
    return max(1, round(x * den)), den


@lru_cache(None)
def overhead_bound(n, k, w, m, r, bits=BITS):
    cost = UNIT * (1 + bits*r*(k+m-2)) + degree_bound(k, r)
    if r < w:
        root = 1 << (bits // 2)
        cost += log_upper(r+1) + n * log_upper(root+1, root-1)
    return cost


@lru_cache(maxsize=16384)
def cross_bound(n, k, w, sizes, bits=BITS, event_bits=EVENT_BITS):
    r = len(sizes) - 1
    coeffs = polynomial(sizes, r < w)
    cost = overhead_bound(n, k, w, sum(sizes), r, bits)
    x, den = propose_point(coeffs, (cost/UNIT + event_bits) / n, bits)
    numerator = sum(c * x**a * den**(r-a) for a, c in enumerate(coeffs))
    cost += n * log_upper(numerator, den**r)
    gain = bits * UNIT + log_lower(x, den)
    assert gain > 0
    threshold = (cost + event_bits*UNIT + gain - 1) // gain
    assert cost - threshold * gain <= -event_bits * UNIT
    return threshold - 1


@lru_cache(None)
def certificate(n, k, w, agreement, bits=BITS):
    assert bits in (64, 128)
    assert 2 <= w <= k < agreement <= n
    pair_bound = cross_bound(n, k, w, (1, 1), bits)
    assert pair_bound < agreement
    excess = {1: [0] * (w+1), 2: [pair_bound] * (w+1)}
    events = 1
    rank_limit = w
    for m in range(3, w+2):
        bounds = [0] * (w+1)
        bounds[1] = (m-1) * pair_bound
        for parts in partitions(m-1):
            r = len(parts)
            if r < 2 or r > rank_limit:
                continue
            cross = cross_bound(n, k, w, (1,) + parts, bits)
            events += 1
            if r == m-1 and cross < m*agreement - n:
                rank_limit = r - 1
                continue
            total = cross + sum(excess[p][r] for p in parts)
            bounds[r] = max(bounds[r], total)
        for r in range(2, w+1):
            bounds[r] = max(bounds[r], bounds[r-1])
        excess[m] = bounds
        if bounds[rank_limit] < m*agreement - n:
            assert comb(m, 2) < 1 << bits
            return m-1, bounds[rank_limit], events
    raise ValueError(f"No certificate at n={n}, k={k}, w={w}, A={agreement}")
