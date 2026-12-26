"""Check the three local builds and the fixed benchmark records."""
import argparse
import csv
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from build import ROOT, check_pin
from benchmarks import catalog, suite
from settings import PROFILES


def run(*args, **kwargs):
    return subprocess.run(args, cwd=ROOT, check=True, **kwargs)


def python(*args, **kwargs):
    return run(sys.executable, '-B', *args, **kwargs)


def check_records(folder, full=False):
    """Validate the paper and regenerate the reports without new timings."""
    from benchmarks.encoding.report import regenerate
    records = ROOT / 'benchmarks'
    python('-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_reproduction.py')
    python('benchmarks/paper/audit.py', *([] if full else ['--quick']))
    python('benchmarks/augmented_lists.py')
    grid = catalog.ENCODING_ARCHIVE
    regenerate(grid, folder)
    for name in ('summary.csv', 'blocks.csv'):
        if (grid / name).read_bytes() != (folder / name).read_bytes():
            raise ValueError(f'Encoding report differs at {name}')
    comparison = folder / 'projected128.csv'
    python('benchmarks/projected_weights.py', '--csv', comparison)
    with comparison.open(newline='') as current, (
            records / 'paper/weights128.csv').open(newline='') as saved:
        # Ignore platform-dependent rounding in displayed logarithms.
        def integers(stream):
            return [row[:-3] for row in csv.reader(stream)]
        if integers(current) != integers(saved):
            raise ValueError('Full-field projection certificates differ from the comparison')
    print('Matched all projected certificate rows.', flush=True)


def check_standalone(folder):
    """Verify in another process, then independently change each public file."""
    for code in PROFILES:
        for fresh in ([False] if code == 'rs' else [False, True]):
            bundle = folder / (code + ('-fresh' if fresh else '-archive'))
            python('run.py', code, '--export', bundle, *(['--random-setup'] if fresh else []))
            args = ['verify.py', code, bundle, '--show-setup']
            if fresh:
                args.extend(['--weights', bundle / 'weights'])
            result = python(*args, capture_output=True, text=True)
            assert 'prover-preprocessing,' not in result.stderr and 'verified' in result.stdout
            for name in ('point.bin', 'value.bin', 'commitment.bin', 'proof.bin'):
                path = bundle / name
                data = path.read_bytes()
                path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
                result = subprocess.run([sys.executable, '-B', *args], cwd=ROOT,
                                        capture_output=True, text=True)
                assert result.returncode == 1 and 'rejected' in result.stderr, result
                path.write_bytes(data)
    print('Verified standalone replay and rejection for all profiles.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--replay', action='store_true',
                        help='Build the executables and replay all 360 timed proofs')
    parser.add_argument('--full-lists', action='store_true',
                        help='Recompute all projected list certificates from scratch')
    args = parser.parse_args()
    network = ['--offline'] if args.offline else []
    check_pin(['--locked', *network])
    with tempfile.TemporaryDirectory(prefix='pcs-test-') as temp:
        folder = Path(temp)
        run('cargo', 'test', '--workspace', '--no-default-features', '--release', '--locked', *network,
            env=dict(os.environ, RUSTFLAGS='-C target-cpu=native'))
        run('cargo', 'test', '--workspace', '--release', '--locked', *network,
            env=dict(os.environ, RUSTFLAGS='-C target-cpu=native'))
        run('clang++', '-std=c++20', '-mcpu=native', '-O3', '-Inative', '-Inative/include',
            'tests/elliptic_fft.cpp', '-o', folder / 'fft')
        run(folder / 'fft')
        print('Matched scalar, interleaved partial and folded elliptic FFTs.', flush=True)
        check_records(folder, args.full_lists)
    if args.replay:
        python('build.py', *network)
        with tempfile.TemporaryDirectory(prefix='pcs-openings-') as temp:
            check_standalone(Path(temp))
        python('run.py', '--all-cases', '--trials', str(suite.N))


if __name__ == '__main__':
    main()
