"""Recheck the plotted measurements, finite list bounds and soundness budgets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys

if __package__:
    from .finite import agreement, UNIT
else:
    from finite import agreement, UNIT

ROOT = Path(__file__).resolve().parent


def compute_list(size):
    n, k, width = size
    return agreement(n, k, width)


def audit_lists(case, stages, widths, bounds, computed, caps):
    """Check the strict inequality, injectivity, and the least OOD count."""
    for j, (stage, width) in enumerate(zip(stages, widths), 1):
        n, k, t = stage.n, stage.k, stage.queries
        A, cap, B = computed[n, k, width]
        assert cap == caps[case['plan'], j] and A == stage.agreement
        assert cap <= width and B[2] < UNIT and (cap+1)*A*UNIT > n*(UNIT+B[cap+1])
        for u in range(1, stage.ood_samples + 1):
            try:
                bounds.bounds(n, k, A, cap, u, t, case['plan'])
            except ValueError:
                continue
            break
        else:
            raise AssertionError(case['plan'])
        assert u == stage.ood_samples
        yield dict(plan=case['plan'], variables=case['variables'], rate=case['rate'], stage=j,
                   n=n, k=k, width=width, weight_bits=64, agreement=A,
                   radius_errors=n-A, cap=cap, unit=UNIT, B2_upper=B[2],
                   B_upper=B[cap+1], margin=(cap+1)*A*UNIT-n*(UNIT+B[cap+1]),
                   ood=u, queries=t)


def audit_trials(case, suite, periods, builds, fixtures, raw, manifest):
    """Validate a single pass against its adjacent metadata and the paper schedule."""
    tag = suite.name(case)
    stem = raw / tag
    meta = json.loads(stem.with_suffix('.json').read_text())
    assert meta['workers'] == case['workers'] and meta['verifier_workers'] == 1
    assert meta['end'] > meta['start']
    if manifest:
        from benchmarks.catalog import backend
        assert manifest['start'] <= meta['start'] < meta['end'] <= manifest['end']
        assert meta['binary_sha256'] == manifest['binaries'][backend(case)]['binary_sha256']
    periods.append((meta['start'], meta['end']))
    assert meta['plan_sha256'] == suite.sha(suite.checked_plan(case))
    assert meta['raw_sha256'] == suite.sha(stem.with_suffix('.csv'))
    assert meta['log_sha256'] == suite.sha(stem.with_suffix('.log'))
    assert builds.setdefault(case['protocol'], meta['binary_sha256']) == meta['binary_sha256']
    v = case['variables']
    trials, messages = suite.validate(case, stem, suite.seeds(v))
    assert fixtures.setdefault(v, messages) == messages
    return suite.summary(case, trials, verifier_workers=meta['verifier_workers'])


def recorded_lists():
    """Load the certified integers for a quick report check, skipping the search."""
    computed = {}
    with (ROOT / 'lists.csv').open() as stream:
        for row in csv.DictReader(stream):
            key = tuple(int(row[k]) for k in ('n', 'k', 'width'))
            cap = int(row['cap'])
            bounds = {2: int(row['B2_upper']), cap + 1: int(row['B_upper'])}
            entry = int(row['agreement']), cap, bounds
            assert computed.setdefault(key, entry) == entry
    return computed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--code', type=Path, default=ROOT.parents[1])
    parser.add_argument('--out', type=Path, help='Regenerate reports in a new or temporary directory')
    parser.add_argument('--measurements', type=Path,
                        help='Complete PCS sweep from run.py --all-cases --out (default: paper archive)')
    parser.add_argument('--quick', action='store_true',
                        help='Check stored certificate integers without repeating the finite search')
    args = parser.parse_args()
    if args.out and args.out.resolve() == ROOT:
        parser.error('Choose a report directory outside the published archive')
    if args.measurements and (not args.out or args.out.exists()):
        parser.error('--measurements requires a new --out directory')
    verify_archive(args.code.resolve(), args.out, measurements=args.measurements,
                   computed=recorded_lists() if args.quick else None)


def verify_archive(code, out=None, *, computed=None, measurements=None):
    """Use fresh certificates by default. A parameter sweep can supply its computed bounds."""

    if str(code) not in sys.path:
        sys.path.insert(0, str(code))
    from benchmarks import bounds, catalog, provenance, report, suite
    catalog.check_plans()
    cases = suite.records()
    # Schedules, certificates and plot templates are fixed. All observations,
    # including the first-round table digests, come from the selected run.
    raw = (measurements or ROOT) / 'raw'
    manifest = None
    if measurements is not None:
        if out is None or out.exists():
            raise ValueError('Use a new output directory for fresh reports')
        manifest = provenance.check_run(measurements, cases, 'pcs')
        if manifest['options'] != dict(trials=suite.N, random_setup=False, fixed_queries=False,
                                       weight_bits=catalog.CONFIG['projection_bits'],
                                       verifier_workers=catalog.CONFIG['verifier_workers']):
            raise ValueError('Fresh reports require the standard paper settings and fixed public weights')
    checked = bounds.audit(ROOT)
    fixtures = {}
    periods, builds, certificates = [], {}, []
    rows = []
    caps = {(r['plan'], r['stage']): r['displayed_cap'] for r in checked}
    codes = {(stage.n, stage.k, w) for c in cases if c['protocol']=='projected'
             for stage, w in zip(c['schedule'].rounds, suite.projection_widths(c))}
    # Both PRS schedules start with the same code. Certify each distinct code once.
    if computed is None:
        ordered = sorted(codes, key=lambda key: -key[2])
        with ProcessPoolExecutor(max_workers=6) as pool:
            computed = dict(zip(ordered, pool.map(compute_list, ordered)))
    assert set(computed) == codes
    base_cases = {(c['variables'], c['rate']): c for c in cases
                  if c['protocol']=='projected' and not c.get('variant')}
    for case in cases:
        stages = case['schedule'].rounds
        if case['protocol'] == 'projected':
            widths = suite.projection_widths(case)
            certificates.extend(audit_lists(case, stages, widths, bounds, computed, caps))
            if case.get('variant'):
                plain = base_cases[case['variables'], case['rate']]
                assert stages[0] == plain['schedule'].rounds[0]
                assert case['fixtures'][0] == plain['fixtures'][0]
                def first_table(c):
                    log = (raw / suite.name(c)).with_suffix('.log')
                    return next(line for line in log.read_text().splitlines()
                                if line.startswith('public-weights,1,'))
                assert first_table(case) == first_table(plain)
        rows.append(audit_trials(case, suite, periods, builds, fixtures, raw, manifest))
    periods.sort()
    assert all(p[1] <= q[0] for p,q in zip(periods, periods[1:]))
    assert len(checked) == 72 and len(periods) == len(cases) == 24
    assert len(certificates) == 36 and len(rows) == 24
    rows.sort(key=lambda r: (r['variables'], r['rate'], report.PAPER_ORDER.index(r['code'])))
    assert len(builds) == 3
    for field in ('fold_bits', 'ood_bits', 'query_bits'):
        print(field, min(r[field] for r in checked))
    print(f"Checked {len(certificates)} projected stages and {len(periods)*suite.N} measured openings.")
    latex = {'pcs-pareto-100.tex': report.figure(rows).replace('EC-ARS', 'ARS'),
             'table-rows.tex': report.table_rows(rows).replace('EC-ARS', 'ARS'),
             'folds.tex': report.fold_tables(rows, cases=cases, root=ROOT).replace('EC-ARS', 'ARS')}
    tables = {'summary.csv': rows,
              'lists.csv': certificates, 'bounds.csv': checked}
    if out is not None:
        out.mkdir(exist_ok=manifest is None, parents=True)
        if manifest:
            provenance.save(out / 'manifest.json', manifest)
        for filename, results in tables.items():
            suite.save(out/filename, results)
        for filename, content in latex.items():
            (out/filename).write_text(content)
    else:
        for filename, results in tables.items():
            with (ROOT/filename).open() as stream:
                archive = list(csv.DictReader(stream))
            assert len(archive) == len(results)
            for saved, row in zip(archive, results):
                for key, value in row.items():
                    if isinstance(value, float):
                        assert abs(float(saved[key])-value) < 1e-9
                    else:
                        assert saved[key] == str(value)
        for filename, content in latex.items():
            assert (ROOT/filename).read_text() == content, filename


if __name__ == '__main__':
    main()
