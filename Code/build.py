"""Build the three paper implementations as a single Cargo workspace."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from benchmarks import provenance, suite

ROOT = Path(__file__).resolve().parent
CODES = ('rs', 'elliptic', 'projected')
PLONKY3 = ROOT / 'vendor' / 'Plonky3'


def source_hash():
    """Bind each tracked relative path and its contents, independent of checkout path."""
    paths = []
    for path in PLONKY3.rglob('*'):
        relative = path.relative_to(PLONKY3)
        if any(part in {'.git', 'target', '__pycache__', '.DS_Store'} for part in relative.parts):
            continue
        if path.name == 'Cargo.lock' or not path.is_file():
            continue
        paths.append(path)
    return provenance.tree_hash(PLONKY3, paths)


def check_pin(flags):
    cmd = ['cargo', 'metadata', '--format-version=1', *flags]
    graph = json.loads(subprocess.check_output(cmd, cwd=ROOT))
    pin = graph['metadata']['plonky3']
    if source_hash() != pin['sha256']:
        raise SystemExit('The shared Plonky3 tree differs from the snapshot pinned in Cargo.toml.')
    seen = set()
    for package in graph['packages']:
        name = package['name']
        if name.startswith('p3-'):
            manifest = Path(package['manifest_path']).resolve()
            if (name in seen or package['version'] != pin['version']
                    or not manifest.is_relative_to(PLONKY3)):
                raise SystemExit(f'Unexpected Plonky3 resolution for {name} at {manifest}')
            seen.add(name)
    if not seen:
        raise SystemExit('Cargo resolved no Plonky3 crates.')
    print(f"Verified {len(seen)} distinct Plonky3 crates from one {pin['version']} snapshot.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('code', choices=(*CODES, 'all'), default='all', nargs='?')
    parser.add_argument('--out', type=Path, default=ROOT / 'build')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--check', action='store_true', help='Only verify the dependency pin')
    args = parser.parse_args()
    flags = ['--locked'] + (['--offline'] if args.offline else [])
    check_pin(flags)
    if args.check:
        return
    selection = ['--workspace'] if args.code == 'all' else ['-p', 'pcs-' + args.code]
    with tempfile.TemporaryDirectory(prefix='pcs-build-') as folder:
        env = dict(os.environ, CARGO_TARGET_DIR=folder, RUSTFLAGS='-C target-cpu=native',
                   BLAKE3_C_SOURCE=str(ROOT / 'vendor/blake3/c'))
        command = ['cargo', 'build', '--release', *selection, *flags]
        record = provenance.build_record(command, env)
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        if provenance.source(build=True)['source_sha256'] != record['source']['source_sha256']:
            raise SystemExit('Source changed during the build. Rebuild from a stable checkout.')
        args.out.mkdir(parents=True, exist_ok=True)
        for code in CODES if args.code == 'all' else [args.code]:
            for prefix, target in [('pcs-', code), ('verify-', 'verify-' + code)]:
                shutil.copy2(Path(folder) / 'release' / (prefix + code), args.out / target)
                binary = args.out / target
                provenance.save(binary.with_suffix('.build.json'),
                                dict(record, binary_sha256=suite.sha(binary)))
                print('Built', binary)


if __name__ == '__main__':
    main()
