"""Rigorous finite list bounds at each actual agreement threshold."""
from functools import lru_cache
from math import isqrt
from bisect import bisect_left
TERM_BITS = 160

def ceildiv(a,b):
    return -(-a//b)


SCALE = 1024


def root1024(value):
    for _ in range(10):
        value = isqrt(value)
    return value


# grid[i] = floor(2^(56+i/1024)).
LOG_GRID = [root1024(1 << (56 * SCALE + i)) for i in range(SCALE + 1)]


def upper_log(a, b=1):
    """Rigorous integer upper bound on 1024 log2(a/b)."""
    exponent = a.bit_length() - b.bit_length()
    if (a << max(0, -exponent)) < (b << max(0, exponent)):
        exponent -= 1
    u, v = a << max(0, -exponent), b << max(0, exponent)
    return exponent * SCALE + bisect_left(LOG_GRID, ceildiv(u << 56, v))


def binomial_log(n, k):
    if k in (0, n):
        return 0
    return k * upper_log(n, k) + (n - k) * upper_log(n, n - k)


@lru_cache(maxsize=600000)
def lower_binomial_log(n,k):
    if k in (0,n):
        return 0
    # The mode of Binomial(n,k/n) has probability at least 1/(n+1).
    # The upper-log grid has spacing 1/SCALE, with less than 2^-56 of
    # downward rounding in its normalized mantissas.
    return max(0,k*(upper_log(n,k)-2) + (n-k)*(upper_log(n,n-k)-2) - upper_log(n+1))

@lru_cache(maxsize=600000)
def upper_binomial_log(n,k):
    return binomial_log(n,k)

@lru_cache(maxsize=64)
def interval_logs(n,A,K,caps):
    all_intervals=[]
    chunk=max(1,n//4096)
    top=min(A,K)
    for z in sorted(set(caps)):
        start=all_intervals[-1][-1]+1 if all_intervals else 0
        while start<=z:
            end=min(z,start+chunk-1)
            log_i=upper_binomial_log(n-start,top-start)
            if A>=K:
                log_i-=lower_binomial_log(A-end,K-end)
            all_intervals.append((log_i,upper_log(n-end,A-end),end))
            start=end+1
    return tuple(all_intervals)

@lru_cache(maxsize=768)
def certify(k, n, h, d, A, *, field_bits=128):
    """Return the strict packed-list exponent and the window cutoff."""
    assert field_bits in (32, 64, 128)
    K=k+h
    assert 1<=k<=A<n and K<n
    shift=max(0,K-A)
    top=min(A,K)
    period=n
    assert h*d<=period
    cap=min(k,4095,period-d+1)
    def rank(j):
        zeros=j*(k-1)
        return h*j-zeros//d
    log_M=upper_binomial_log(n,A)+SCALE*(field_bits*(n-A)+TERM_BITS)
    log_B=upper_binomial_log(n,top)
    if A>=K:
        log_B-=lower_binomial_log(A,K)
    zero_choice=ceildiv(upper_binomial_log(n,K),SCALE) if K<=n//2 else n
    caps=[]
    ranks=[0]
    for j in range(1,cap+1):
        r=rank(j)
        effective=r-j*shift
        ranks.append(effective)
        if log_M+j*log_B<=field_bits*SCALE*effective:
            break
        s=min(K-j+1,K-j+ceildiv(zero_choice+TERM_BITS+1-field_bits*r,field_bits*j))
        if not 1<=s<=A:
            return None
        caps.append(min(s-1,caps[-1]) if caps else s-1)
    else:
        return None
    if not caps:
        return 1, j
    # The list theorem permits a separate valid tilt for each dimension.
    cumulative=0
    size=[]
    logs=[]
    for z in caps:
        g=upper_log(n-z,A-z)
        cumulative+=g
        size.append(cumulative+1)
        logs.append(g)
    buf=interval_logs(n,A,K,tuple(caps))
    best=size.copy()
    for denominator in (5, 6, 7, 8, 9, 10, 12, 15, 20, 4, 3, 2, 1):
        tilt=max(1,n//denominator)
        peaks={}
        peak=0
        for interval, g, end in buf:
            peak=max(peak,interval+tilt*g)
            peaks[end]=peak
        count=log_B+tilt*logs[0]
        for dim, z in enumerate(caps,1):
            if dim>1:
                count+=peaks[z]
            bound=(log_M-field_bits*SCALE*ranks[dim]+caps[0]*upper_log(dim)+count)
            best[dim-1]=min(best[dim-1],ceildiv(bound,tilt))
    assert 2*j-1 < 1<<(TERM_BITS-145)
    bits=ceildiv(max(SCALE,*best)+1,SCALE)
    return (bits, j) if bits < 1000 else None

if __name__=='__main__':
    from plan import Plan
    from pathlib import Path
    import bounds
    assert __debug__
    base=Path(__file__).resolve().parent / "paper"
    cases=bounds.audit(base)
    below=total=0
    for row in cases:
        family=row["plan"].split("-")[0]
        if family!="elliptic":
            continue
        stage = Plan.read(base / 'plans' / row['plan']).rounds[row['stage'] - 1]
        k, n, h, d = stage.k, stage.n, stage.checks, stage.spacing
        w, stride, bits, dim = stage.window, stage.stride, stage.list_bits, stage.dimension
        A=row['A']
        b,r=certify(k,n,h,d,A)
        assert b<=bits and d+r-1<=w and 1<=r<=dim
        assert (h-1)*stride<k+h and (1<<(h-1).bit_length())*stride<=n
        below+=A<k+h
        total+=1
    assert (total,below)==(18,10)
    print(f"Verified {total} augmented stages including {below} below the parent dimension.")
