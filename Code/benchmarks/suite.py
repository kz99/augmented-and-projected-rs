"""Shared fixture generation, replay validation and timing summaries."""
import csv
import hashlib
import json
import math
import re
import tempfile
from pathlib import Path
from statistics import median

if __package__:
    from .catalog import CODES, CONFIG, HERE, N, OPTIMIZED, PAPER, projection_widths, records
else:
    from catalog import CODES, CONFIG, HERE, N, OPTIMIZED, PAPER, projection_widths, records

if not __debug__:
    raise SystemExit('Run without -O to keep all validation checks enabled.')

FILTER = ('PROX_', 'PCS_', 'PAIRED_', 'RAYON_', 'ELLIPTIC_', 'WINOGRAD_')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def name(case):
    return case['plan'].removesuffix('.tsv')


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def seeds(variables):
    data = json.loads((HERE / 'seeds.json').read_text())
    values = data[str(variables)]
    assert len(set(values)) == len(values) == N + 1
    return values


def checked_plan(case):
    """Require the generated v1 bytes to match the recorded transcript before replay."""
    plan = case['schedule']
    path = PAPER / 'plans' / case['plan']
    if path.read_bytes() != plan.render().encode():
        raise ValueError(f'Plan differs from the recorded schedule at {path}')
    return path


def prepare(base, case):
    """Generate deterministic weight files once per sweep."""
    base.mkdir(parents=True, exist_ok=True)
    for item in case['fixtures']:
        target = base / item['name']
        if target.exists():
            assert target.stat().st_size == item['size']
            continue
        with tempfile.NamedTemporaryFile(dir=base, delete=False) as f:
            for offset in range(0, item['size'], item['chunk']):
                seed = item['prefix'].encode() + offset.to_bytes(8, 'little')
                size = min(item['chunk'], item['size'] - offset)
                f.write(hashlib.shake_256(seed).digest(size))
        Path(f.name).replace(target)


def schedule_fields(case, stages):
    """CSV fields determined by the code and its opening schedule."""
    return dict(queries='/'.join(str(s.queries) for s in stages),
                ood='/'.join(f'{s.ood_samples}+{s.second_batch}' for s in stages),
                setup_bytes=str(sum(t['size'] for t in case['fixtures'])))


def check_trial(row, expected, tag, *, changed_weights=False):
    """Compare replays. New weights change the transcript and multiproof length."""
    assert row.keys() == expected.keys(), tag
    if changed_weights:
        assert int(row['proof_bytes']) > 0
        assert row['proof_digest'] != expected['proof_digest']
        assert row['commitment_digest'] != expected['commitment_digest']
    for field in row:
        if field.endswith('_ms'):
            continue
        if changed_weights and field in ('proof_digest', 'commitment_digest', 'proof_bytes'):
            continue
        assert row[field] == expected[field], (tag, row['trial'], field)


def validate_log(case, lines, seeds, *, verifier_workers):
    """Check the worker counts, weight tables and fixtures for any trial count."""
    assert any(f"each of {case['workers']} distinct threads" in line for line in lines)
    worker, = [s for s in lines if s.startswith('verifier-workers,')]
    assert worker.startswith(f'verifier-workers,{verifier_workers},')
    if verifier_workers == 1:
        assert worker == 'verifier-workers,1,dispatches,0'
    tables = [line.split(',') for line in lines if line.startswith('public-weights,')]
    assert [(int(i), int(size)) for _, i, size, _ in tables] == [
        (i, t['size']) for i, t in enumerate(case['fixtures'], 1)]
    fixtures = [line.split(',')[1:] for line in lines if line.startswith('fixture,')]
    assert [x[:2] for x in fixtures] == [[str(j), seed] for j, seed in enumerate(seeds)]
    assert all(len(x) == 5 and all(re.fullmatch('[0-9a-f]{64}', s) for s in x[1:]) for x in fixtures)
    assert all(len({x[i] for x in fixtures}) == len(seeds) for i in range(1, 5))
    return fixtures, tables


def validate(case, stem, seeds, *, verifier_workers=1):
    """Read the first accepted pass and check its shape, fixtures and public tables."""
    stages = case['schedule'].rounds
    rows = list(csv.DictReader(stem.with_suffix('.csv').read_text().splitlines()))
    lines = stem.with_suffix('.log').read_text().splitlines()
    assert len(rows) == N
    fixtures, _ = validate_log(case, lines, seeds, verifier_workers=verifier_workers)
    expected = dict(schedule_fields(case, stages), profile=case['family'],
                    vars=str(case['variables']), rate=str(case['rate']),
                    terminal=str(CONFIG['terminal']),
                    folds='/'.join(str(1 << s.fold_bits) for s in stages),
                    log_rates='/'.join(str(s.log_rate) for s in stages))
    for j, row in enumerate(rows, 1):
        assert int(row['trial']) == j
        for key, value in expected.items():
            assert row[key] == value, (name(case), j, key)
        for key in ('commit_ms', 'open_ms', 'verify_ms', 'proof_bytes', 'commit_bytes'):
            assert 0 < float(row[key]) < math.inf
    for key in ('commitment_digest', 'proof_digest'):
        digests = {row[key] for row in rows}
        assert len(digests) == N and all(re.fullmatch('[0-9a-f]{64}', d) for d in digests)
    return rows, fixtures


def summary(case, rows, *, verifier_workers):
    """Add commitment and opening costs per message before taking the median."""
    commit = [float(row['commit_ms']) for row in rows]
    opening = [float(row['open_ms']) for row in rows]
    prover = sorted(c + o for c, o in zip(commit, opening))
    sizes = [(int(row['commit_bytes']) + int(row['proof_bytes'])) / 1024 for row in rows]
    count = len(rows)
    return dict(variables=case['variables'], rate=case['rate'],
                code=CODES[case['protocol']] + ('*' if case.get('variant') else ''),
                workers=case['workers'], trials=count, commit_ms=median(commit),
                open_ms=median(opening), prover_ms=median(prover),
                verify_ms=median(float(row['verify_ms']) for row in rows),
                total_KiB=median(sizes), queries=rows[0]['queries'],
                ood=rows[0]['ood'].replace('+0', ''),
                p25_ms=prover[count // 4], p75_ms=prover[3 * count // 4],
                verifier_workers=verifier_workers)
