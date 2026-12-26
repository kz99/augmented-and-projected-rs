"""Replay the paper fixtures or verify fresh random code weights."""
import argparse
import csv
import fcntl
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from benchmarks import provenance, suite
from settings import (PROFILES, backend, environment, execution_options,
                      profile, projection_case, select_cases)


def run_case(base, case, args, fixture_dir):
    """Run the chosen schedule against the corresponding published fixtures.

    Full-field projections can change the schedule. The reference messages
    still come from the original case, identified by base.
    """
    trials = args.trials
    export = args.export
    tag = suite.name(base)
    code = backend(case)
    exe = args.bin.resolve() / code
    if not exe.is_file():
        raise SystemExit(f'Missing {exe}. Run python3 build.py {code} first.')
    plan = suite.checked_plan(case)
    size = case['variables']
    recorded = suite.PAPER / 'raw'
    seeds = suite.seeds(size)
    reference, fixtures = suite.validate(base, recorded / tag, seeds)
    env = environment(case, verifier_workers=args.verifier_workers)
    fresh = bool(args.random_setup and case['fixtures'])
    if export is not None:
        export.mkdir(parents=True, exist_ok=False)
        env['PCS_EXPORT'] = str(export)
        if fresh:
            (export / 'weights').mkdir()
            env['PCS_EXPORT_WEIGHTS'] = str(export / 'weights')
    seeds = seeds[:trials + 1]
    env['PCS_SHARED_SEEDS'] = '\n'.join(seeds)
    if fresh:
        env['PCS_RANDOM_SETUP'] = '1'
    elif case['fixtures']:
        suite.prepare(fixture_dir, case)
        env['PCS_WEIGHTS'] = str(fixture_dir)
    result = subprocess.run([exe, plan, str(trials)], env=env, text=True, capture_output=True)
    if result.returncode:
        raise SystemExit(result.stderr)
    rows = list(csv.DictReader(io.StringIO(result.stdout)))
    lines = result.stderr.splitlines()
    checks, tables = suite.validate_log(case, lines, seeds, verifier_workers=args.verifier_workers)
    assert checks == fixtures[:len(seeds)] and len(rows) == trials
    changed = fresh or args.weight_bits == 128
    if changed:
        assert len({digest for _, _, _, digest in tables}) == len(tables)
        fields = suite.schedule_fields(case, case['schedule'].rounds)
        reference = [dict(ref, **fields) for ref in reference]
    for row, ref in zip(rows, reference):
        suite.check_trial(row, ref, tag, changed_weights=changed)
    summary = suite.summary(case, rows, verifier_workers=args.verifier_workers)
    status = "verified (random weights)" if fresh else "matched"
    if args.weight_bits == 128:
        status = 'verified (128-bit' + (', fixed counts' if args.fixed_queries else ', improved radius') + (
            ', random weights)' if fresh else ')')
    print(f"{profile(case):13}  2^{size}  1/{case['rate']:<2}  {summary['prover_ms']:10.3f}  "
          f"{summary['verify_ms']:10.3f}  {summary['total_KiB']:10.2f}  {trials} {status}", flush=True)

    if args.show_setup:
        for line in lines:
            if line.startswith(('fft-plan,', 'normalize-weights,', 'prover-preprocessing,',
                                'verifier-preprocessing,', 'public-weights,', 'verifier-workers,')):
                print('  ', line)
    return rows, result.stderr, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('code', choices=(*PROFILES, 'all'), nargs='?', default='all')
    parser.add_argument('--trials', type=int, choices=range(1, suite.N + 1),
                        help='Timed messages per case. Defaults to one for a smoke test or 15 for a sweep.')
    parser.add_argument('--random-setup', action='store_true',
                        help='Sample fresh public weights per stage for elliptic and projected RS')
    parser.add_argument('--export', type=Path,
                        help='Save the first timed public opening in a new directory')
    parser.add_argument('--encoding', action='store_true',
                        help='Run the encoding-only grid with matched RS controls (requires --out)')
    parser.add_argument('--out', type=Path, help='New directory for trial CSVs, logs and summary')
    parser.add_argument('--all-cases', action='store_true',
                        help='Replay both rates at all available sizes for the selected code(s)')
    execution_options(parser, encoding="--encoding" in sys.argv[1:])
    args = parser.parse_args()
    if args.trials is None:
        args.trials = suite.N if args.all_cases or args.encoding else 1
    if args.encoding:
        if args.out is None or args.out.exists():
            parser.error('--encoding needs --out with a new directory')
        if (args.variables or args.all_cases or args.code != 'all' or args.export
                or args.random_setup or args.weight_bits != 64 or args.fixed_queries
                or args.show_setup or args.trials != suite.N or args.verifier_workers != suite.CONFIG['verifier_workers']):
            parser.error('--encoding accepts --out, --rate and --bin, with 15 trials per encoder')
        from benchmarks.encoding.grid import run_grid
        from build import CODES, ROOT
        if args.bin == ROOT / 'build' and any(not (args.bin / name).is_file() for name in CODES):
            subprocess.run([sys.executable, '-B', ROOT / 'build.py'], check=True)
        only_rate = int(args.rate.split('/')[1]) if args.rate else None
        run_grid(args.bin.resolve(), args.out, only_rate=only_rate)
        print('Encoding times and matched RS ratios:', args.out / 'summary.csv')
        parser.exit()
    if (args.weight_bits == 128 and args.code != 'projected') or (
            args.fixed_queries and args.weight_bits != 128):
        parser.error('Use projected --weight-bits 128 for the full-field comparison')
    if args.all_cases and (args.rate or args.variables):
        parser.error('--all-cases selects both rates and every size')
    cases = select_cases(args.code, args.variables, args.rate, args.all_cases)
    if not cases:
        parser.error('No matching benchmark configuration.')
    if args.export and (len(cases) != 1 or args.export.exists()):
        parser.error('--export requires one case and a new directory')
    if args.out and args.out.exists():
        parser.error('--out requires a new directory')
    print('Code           Size  Rate   Prover ms   Verify ms   Total KiB  Trials')
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    selected = [projection_case(c, args.weight_bits, args.fixed_queries) for c in cases]
    summaries = []
    with open('/tmp/prox-rs-timing.lock', 'a+') as lock, tempfile.TemporaryDirectory() as temp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.out:
            manifest = provenance.start(args.out, args.bin, selected, 'pcs', trials=args.trials,
                                        verifier_workers=args.verifier_workers, random_setup=args.random_setup,
                                        weight_bits=args.weight_bits, fixed_queries=args.fixed_queries)
        for base, case in zip(cases, selected):
            start = time.time()
            rows, log, summary = run_case(base, case, args, Path(temp))
            if args.out:
                end = time.time()
                stem = args.out / 'raw' / suite.name(base)
                suite.save(stem.with_suffix('.csv'), rows)
                stem.with_suffix('.log').write_text(log)
                provenance.save_trial(stem, case, manifest['binaries'][backend(case)], start, end,
                                      args.verifier_workers)
                summaries.append(summary)
                suite.save(args.out / 'summary.csv', summaries)
        if args.out:
            provenance.finish(args.out, manifest)


if __name__ == '__main__':
    main()
