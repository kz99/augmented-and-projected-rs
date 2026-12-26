"""Check rotation, setup, sample agreement and paired RS baselines before reporting."""
from collections import defaultdict
import csv
from decimal import Decimal
from itertools import groupby
from statistics import median

from benchmarks import catalog, suite


def inputs(folder, cases, rate):
    names = [suite.name(c) for c in cases]
    with (folder / f'r{rate}.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(names) * suite.N
    times = defaultdict(list)
    for i, row in enumerate(rows):
        trial, pos = divmod(i, len(names))
        name = names[(3 * trial + pos) % len(names)]
        assert row['key'] == name and int(row['position']) == pos + 1
        assert int(row['trial']) == trial + 1 and row['hash_first'] == str(trial % 2 == 1).lower()
        value = Decimal(row['encode_ms'])
        assert value.is_finite() and value > 0
        times[name].append(value)
    expected = suite.seeds(catalog.CONFIG['encoding']['seed_variables'])
    fixtures = set()
    for case in cases:
        assert (folder / 'plans' / case['plan']).read_text() == case['schedule'].render()
        log = (folder / 'logs' / (suite.name(case) + '.log')).read_text().splitlines()
        for check in (f"peak_threads={case['workers']}", 'validated_root=true', 'scalar_reference=514'):
            assert check in log
        messages = tuple(r.split(',', 2)[2] for r in log if r.startswith('fixture,'))
        assert [r.split(',')[0] for r in messages] == expected
        fixtures.add(messages)
        sizes = [int(line.split(',')[2]) for line in log if line.startswith('public-weights,')]
        assert sizes == [f['size'] for f in case['fixtures']]
    assert len(fixtures) == 1
    return times


def regenerate(folder, out=None, *, only_rate=None):
    out = out or folder
    out.mkdir(exist_ok=True, parents=True)
    rows, blocks = [], []
    for rate, cases in groupby(catalog.encoder_cases(only_rate), key=lambda c: c['rate']):
        cases = list(cases)
        times = inputs(folder, cases, rate)
        rs = median(times[f'r{rate}-RS'])
        for case in cases:
            name = suite.name(case)
            values = times[name]
            t = median(values)
            thirds = [median(values[i:i+5]) for i in range(0, suite.N, 5)]
            blocks.append([name, *thirds, t, max(thirds) / min(thirds)])
            if case['code'] == 'RS':
                continue
            stage, = case['schedule'].rounds
            rows.append(dict(code=case['code'], rate=f'1/{rate}', spacing=stage.spacing or '',
                             width=case['width'], k=stage.k, n=stage.n, interleaves=1 << stage.fold_bits,
                             workers=case['workers'], trials=len(values), encoding_ms=t,
                             rs_ms=rs, relative_to_rs=round(t / rs, 8)))
    order = ['EC-ARS'] + [f'PRS-{b}' for b in catalog.CONFIG['encoding']['projection_bits']]
    rows.sort(key=lambda row: order.index(row['code']))
    with (out / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with (out / 'blocks.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['configuration', 'block1_ms', 'block2_ms', 'block3_ms', 'median_ms', 'max_min'])
        writer.writerows(blocks)
    print(f'Checked {len(blocks)} encoders and {len(blocks)*suite.N} recorded timings.')
    return rows
