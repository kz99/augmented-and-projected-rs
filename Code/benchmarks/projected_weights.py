"""Check all 128-bit projected schedules using the recursive list bound."""
import argparse
import csv
from pathlib import Path
from math import comb
if __package__:
    from . import projection_bound as lists, suite
    from .bounds import GOAL, bounds
else:
    import projection_bound as lists, suite
    from bounds import GOAL, bounds

BITS = 128


def select(n, k, width):
    """Find the smallest certified agreement with list cap at most width."""
    # Each part of size p contributes at most excess[p] coincidences.
    # cross_bound already returns the strict integer bound T - 1.
    excess = [0, 0]
    events = 0
    for m in range(2, width + 2):
        partitions = lists.partitions(m - 1)
        events += len(partitions)
        excess.append(max(
            lists.cross_bound(n, k, width, (1,) + parts, BITS)
            + sum(excess[p] for p in parts) for parts in partitions))
    assert excess[2] < n
    # A list of m words would require at least m*A - n coincidences.
    agreement, cap = min(((n + excess[m]) // m + 1, m - 1)
                         for m in range(2, width + 2))
    assert comb(cap + 1, 2) < 1 << BITS
    # Cross-check the plan with the rank-aware checker used for the archive.
    checked_cap, _, _ = lists.certificate(n, k, width, agreement, BITS)
    assert checked_cap <= cap and excess[cap + 1] < (cap + 1) * agreement - n
    queries = 1
    while (agreement - 1)**queries * GOAL > n**queries:
        queries += 1
    for samples in range(1, 129):
        try:
            checks = bounds(n, k, agreement, cap, samples, queries, 'full-field projection')
        except ValueError:
            continue
        return agreement, cap, queries, samples, excess[cap + 1], events, checks
    raise ValueError('No valid OOD sample count')


def check():
    output = suite.PAPER / 'plans' / 'weights128'
    rows = []
    for case in suite.records():
        if case['protocol'] != 'projected' or case.get('variant'):
            continue
        source = suite.checked_plan(case)
        rounds = case['schedule'].rounds
        fields = source.read_text().split()
        width = int(case['environment']['PROX_PROJECTED_WIDTH'])
        for i, stage in enumerate(rounds, 1):
            assert not any(stage.loss) and not stage.second_batch
            n, k = stage.n, stage.k
            a, cap, queries, samples, upper, events, checks = select(n, k, width)
            assert a <= stage.agreement
            # The old, more conservative agreement is also valid for the control.
            bounds(n, k, stage.agreement, width, stage.ood_samples, stage.queries, source)
            entry = fields[i+2].split(',')
            entry[8], entry[10], entry[12], entry[13] = map(str, (
                (cap-1).bit_length(), samples, queries, a))
            fields[i+2] = ','.join(entry)
            rows.append(dict(variables=case['variables'], rate=case['rate'], stage=i,
                             width=width, n=n, k=k, A64=stage.agreement, A128=a,
                             radius64=1-stage.agreement/n, radius128=1-a/n, list_cap=cap,
                             queries64=stage.queries, queries128=queries, ood=samples,
                             excess_upper=upper, excess_required=(cap+1)*a-n,
                             events=events, **checks))
        path = output / source.name
        plan = '\t'.join(fields) + '\n'
        assert path.read_text() == plan, path
        print(source.name, '/'.join(str(row['queries128']) for row in rows[-len(rounds):]), flush=True)
    assert len(rows) == 18
    assert sum(row['events'] for row in rows) < 1 << (lists.EVENT_BITS-160)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, help='Save the per-stage certificates')
    args = parser.parse_args()
    results = check()
    if args.csv:
        with args.csv.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
