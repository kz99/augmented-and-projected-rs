"""Check zero-loss plans and 100-bit per-move bounds using only the standard library.

The paper directory holds the v1 plan snapshots and independent certificates.
The augmented and projected list caps are hypotheses from the finite code
certificates. This checker recomputes the RS bounds and all protocol errors.
All security comparisons are integer comparisons. Logarithms are for display.
"""
import argparse
import csv
from math import comb, log2
from pathlib import Path

if __package__:
    from .plan import Plan
    from .catalog import CONFIG, CODES, OPTIMIZED, PAPER, projection_widths, records
else:
    from plan import Plan
    from catalog import CONFIG, CODES, OPTIMIZED, PAPER, projection_widths, records


Q = 2**128
GOAL = 2**CONFIG['security_bits']


def require(ok, where, reason):
    if not ok:
        raise ValueError(f'{where}: {reason}')


def bounds(n, k, A, L, samples, queries, where):
    """A is unchanged at all five depths of a 16-way fold."""
    m = k.bit_length() - 1
    require(k == 2**m and k <= A < n-1 and L >= 1, where, 'invalid code parameters')
    require(samples > 0 and queries > 0, where, 'missing OOD samples or queries')
    M = n-A+1
    require((M+2)*GOAL <= Q, where, 'fold error exceeds target')
    # The geometric series count prefixes 0..4 for pairs and 0..3 for triples.
    pairs = (Q**5-1)//(Q-1) * comb(L, 2)
    triples = (Q**4-1)//(Q-1) * comb(Q, 3) * L**3
    # A violation with M+1 distinct challenges requires at least D surviving
    # noncollinear triples. Use Markov on triples, union bound on pairs.
    D = comb(M, 2)
    numerator = (D*pairs+triples)*m**samples + D*Q**(samples-1)
    denominator = D*Q**samples
    # Reserve a 1/Q batching error, even on a simultaneous draw.
    require(numerator*GOAL <= denominator, where, 'OOD and batching error exceeds target')
    require(numerator*Q <= denominator*(M+2), where, 'OOD exceeds the fold budget')
    require((A-1)**queries*GOAL <= n**queries, where, 'query error exceeds target')
    require((A-1)**(queries-1)*GOAL > n**(queries-1), where, 'redundant query')
    return dict(fold_bits=128-log2(M+2),
                ood_bits=log2(denominator)-log2(numerator),
                query_bits=queries*(log2(n)-log2(A-1)))


def audit(root):
    manifest = records()
    profiles = [*CODES, OPTIMIZED]
    expected = {(p,v,r) for p in profiles for v in (16,20,24) for r in (4,16)}
    with (root/'certificates.csv').open(newline='') as stream:
        certs = {}
        for c in csv.DictReader(stream):
            key = (c['code'], int(c['log_symbols']), c['initial_rate'], int(c['stage']))
            require(key not in certs, key, 'duplicate certificate')
            certs[key] = c
    checked = []
    for setting in manifest:
        p,v,r = (setting[x] for x in ('protocol','variables','rate'))
        name = setting['plan']
        profile = setting.get('variant', p)
        optimized = profile == OPTIMIZED
        require((profile,v,r) in expected and (not optimized or p=='projected'),
                name, 'unexpected or duplicate setting')
        expected.remove((profile,v,r))
        label = CODES[p] + ('*' if optimized else '')
        require(setting['workers']==8 and setting['environment']['PCS_WORKERS']=='8',
                name, 'wrong worker count')
        plan = Plan.read(root / 'plans' / name)
        require(plan == setting['schedule'], name, 'v1 file differs from config.json')
        require(plan.family==setting['family']==('projected-self' if p=='projected' else p),
                name, 'wrong code family')
        require(plan.variables == v and 2**plan.initial_log_rate == r and 4*len(plan.rounds) == v-8,
                name, 'incorrect message size, initial rate or terminal size')
        fixtures = setting['fixtures']
        require(len(fixtures)==(0 if p=='scalar-johnson-ood' else len(plan.rounds)),
                name, 'wrong number of fixed code tables')
        widths = projection_widths(setting) if p == 'projected' else ()
        for i, stage in enumerate(plan.rounds, 1):
            where = f'{name} stage {i}'
            c = certs.pop((label,v,f'1/{r}',i))
            k, n, A = stage.k, stage.n, stage.agreement
            u, t, bits = stage.ood_samples, stage.queries, stage.list_bits
            L = int(c['full_radius_list_cap'])
            rate_ok = (2**stage.log_rate == r if i==1 else
                       stage.log_rate-plan.rounds[i-2].log_rate in ((1,2) if optimized else (1,)))
            require(stage.fold_bits == 4 and rate_ok
                    and k == 2**(v-4*i) and n == k*2**stage.log_rate,
                    where, 'folding or rate schedule mismatch')
            require(stage.loss == (0, 0, 0, 0) and stage.second_batch == 0, where, 'loss or staggered OOD')
            require([k,n,A,u,t]==[int(c[f]) for f in ('k','n','A_initial',
                    'full_radius_ood_counting','full_radius_queries_100')],
                    where, 'plan differs from certificate')
            require(bits==(L-1).bit_length(), where, 'wrong list exponent')
            if p=='scalar-johnson-ood':
                require(A*A>n*(k-1), where, 'outside the Johnson bound')
                johnson = n*(A-k+1)//(A*A-n*(k-1))
                require(L==johnson*Q//(Q-n+A), where, 'wrong interleaved Johnson cap')
            elif p=='projected':
                env = setting['environment']
                width = widths[i-1]
                require(widths[0] == {4:13,16:25}[r] and 1 <= L <= width < k
                        and (optimized or width == widths[0] == L)
                        and int(env['PROX_PROJECTED_TAP_BITS'])==64,
                        where, 'projection mismatch')
                require(fixtures[i-1]['name']==f'taps-{k}-{n}-{width}-64.bin' and
                        fixtures[i-1]['size']==n*(width-1)*8, where, 'wrong projection table')
            else:
                h, d, w, stride = stage.checks, stage.spacing, stage.window, stage.stride
                require(L==2**bits-1 and 1<=stage.dimension<=w-d+1, where, 'invalid augmented cap or rank')
                require(fixtures[i-1]['name']==f'{k}-{n}-{h}-{stride}-{w}.bin' and
                        fixtures[i-1]['size']==16*h*w, where, 'wrong augmentation table')
                require(h*d<=n, where, 'invalid spacing')
            # Recheck the slightly larger rounded caps actually displayed in the paper.
            shown=L if p=='projected' else 1<<bits
            checked.append(dict(plan=name,stage=i,k=k,n=n,A=A,list_cap=L,displayed_cap=shown,list_bits=bits,
                                ood=u,queries=t,**bounds(n,k,A,shown,u,t,where)))
    require(not expected and not certs and len(checked)==18*len(profiles), root, 'incomplete coverage')
    return checked


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', type=Path, default=PAPER)
    parser.add_argument('--out', type=Path, help='optional per-stage CSV')
    args = parser.parse_args()
    rows = audit(args.directory)
    if args.out:
        with args.out.open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Checked {len(set(r['plan'] for r in rows))} schedules, {len(rows)} stages "
          f"and {4*len(rows)} sequential folds.")
    for metric in ('query_bits','fold_bits','ood_bits'):
        low = min(rows,key=lambda r:r[metric])
        print(f"{metric} minimum {low[metric]:.8f} ({low['plan']} stage {low['stage']})")
