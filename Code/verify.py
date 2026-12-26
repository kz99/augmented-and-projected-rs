"""Verify an exported opening with an independently selected public schedule."""
import argparse
from pathlib import Path
import subprocess
import tempfile

from benchmarks import suite
from settings import PROFILES, backend, environment, execution_options, projection_case, select_cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('code', choices=PROFILES)
    parser.add_argument('directory', type=Path, help='Public opening exported by run.py')
    parser.add_argument('--weights', type=Path, help='Trusted public weights for a fresh setup')
    execution_options(parser)
    args = parser.parse_args()
    case, = select_cases(args.code, args.variables, args.rate)
    try:
        case = projection_case(case, args.weight_bits, args.fixed_queries)
    except ValueError as error:
        parser.error(str(error))
    exe = args.bin.resolve() / ('verify-' + backend(case))
    if not exe.is_file():
        parser.error(f'Missing {exe}. Run python3 build.py first.')
    plan = suite.checked_plan(case)
    env = environment(case, verifier=True, verifier_workers=args.verifier_workers)
    # Never accept a plan or public tables implicitly from the proof directory.
    with tempfile.TemporaryDirectory(prefix='pcs-verifier-') as folder:
        if args.weights is not None:
            if not case['fixtures']:
                parser.error('Ordinary RS has no public weight tables.')
            for item in case['fixtures']:
                path = args.weights / item['name']
                if not path.is_file() or path.stat().st_size != item['size']:
                    parser.error(f'Missing or incorrectly sized public table {path}')
            env['PCS_WEIGHTS'] = str(args.weights)
        elif case['fixtures']:
            suite.prepare(Path(folder), case)
            env['PCS_WEIGHTS'] = folder
        result = subprocess.run([exe, plan, args.directory], env=env, capture_output=True, text=True)
    if result.returncode or args.show_setup:
        import sys
        print(result.stderr, file=sys.stderr, end='')
    print(result.stdout, end='')
    return result.returncode


if __name__ == '__main__':
    raise SystemExit(main())
