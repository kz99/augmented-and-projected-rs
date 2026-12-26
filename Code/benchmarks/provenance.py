"""Small build and run manifests. Never infer a binary's origin from the current checkout."""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

from . import catalog, suite

ROOT = catalog.HERE.parent


def command(*args):
    try:
        return subprocess.check_output(args, cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def tree_hash(root, paths):
    """Hash relative paths and file contents in deterministic order."""
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode() + b'\0')
        digest.update(bytes.fromhex(suite.sha(path)))
    return digest.hexdigest()


def source(*, build=False):
    """Fingerprint build inputs, plus benchmark scripts when recording a run."""
    revision = command('git', 'rev-parse', 'HEAD')
    # Include untracked source files so a local edit also changes the digest.
    paths = [ROOT / f for f in ('Cargo.toml', 'Cargo.lock', 'build.py')]
    folders = ['src', 'cli', 'native', 'protocols', 'vendor']
    if not build:
        folders.append('benchmarks')
        paths.extend([ROOT / 'run.py', ROOT / 'reproduce.py', ROOT / 'settings.py'])
    for folder in folders:
        paths.extend(p for p in (ROOT / folder).rglob('*') if p.is_file()
                     and p.suffix in {'.toml', '.rs', '.py', '.cpp', '.hpp', '.c', '.h', '.S'})
    status = command('git', 'status', '--porcelain', '--', '.') if revision else None
    return dict(revision=revision, dirty=bool(status) if status is not None else None,
                source_sha256=tree_hash(ROOT, paths))


def host():
    compilers = {key: command(os.environ.get(key, default), '--version')
                 for key, default in [('CC', 'cc'), ('CXX', 'c++')]}
    try:
        memory = os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGESIZE')
    except (OSError, ValueError):
        memory = int(command('sysctl', '-n', 'hw.memsize') or 0) or None
    return dict(os=platform.platform(), arch=platform.machine(),
                cpu=command('sysctl', '-n', 'machdep.cpu.brand_string') or platform.processor(),
                cores=os.cpu_count(), memory_bytes=memory,
                python=platform.python_version(), rustc=command('rustc', '-Vv'),
                cargo=command('cargo', '-V'), **compilers)


def save(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')


def build_record(flags, env):
    return dict(source=source(build=True), host=host(), flags=flags,
                tool_settings={k: env.get(k) for k in
                               ('RUSTFLAGS', 'CFLAGS', 'CXXFLAGS', 'CC', 'CXX', 'RUSTC')})


def binary_info(path):
    digest = suite.sha(path)
    manifest = path.with_suffix('.build.json')
    build = None
    if manifest.exists():
        build = json.loads(manifest.read_text())
        if build['binary_sha256'] != digest:
            raise ValueError(f'Build record does not match {path}. Rebuild with build.py.')
    return dict(binary_sha256=digest, build=build)


def inputs():
    return {f'{name}_sha256': suite.sha(suite.HERE / f'{name}.json') for name in ('seeds', 'config')}


def case_settings(cases):
    """Use one description of each schedule for both recording and replay."""
    settings = {}
    for case in cases:
        plan = case['schedule'].render().encode()
        settings[suite.name(case)] = dict(workers=case['workers'], tuning=case['environment'],
                                          plan_sha256=hashlib.sha256(plan).hexdigest())
    return settings


def encoding_files(folder, cases):
    """Cover each rate CSV once, plus each encoder's plan and validation log."""
    paths = {f'r{case["rate"]}.csv' for case in cases}
    for case in cases:
        paths.add('plans/' + case['plan'])
        paths.add('logs/' + suite.name(case) + '.log')
    return {name: suite.sha(folder / name) for name in sorted(paths)}


def start(output, binary_dir, cases, kind, **options):
    """Record only explicit settings, never the entire process environment."""
    names = sorted({catalog.backend(c) for c in cases})
    binaries = {name: binary_info(binary_dir / name) for name in names}
    manifest = dict(kind=kind, start=time.time(), source=source(), host=host(),
                    arguments=sys.argv[1:], options=options, binaries=binaries,
                    cases=case_settings(cases), load_filter=False, **inputs())
    save(output / 'manifest.json', manifest)
    return manifest


def finish(output, manifest):
    manifest['end'] = time.time()
    save(output / 'manifest.json', manifest)


def save_trial(stem, case, binary, start, end, verifier_workers):
    save(stem.with_suffix('.json'), dict(
        start=start, end=end, workers=case['workers'], verifier_workers=verifier_workers,
        binary_sha256=binary['binary_sha256'], plan_sha256=suite.sha(suite.checked_plan(case)),
        raw_sha256=suite.sha(stem.with_suffix('.csv')), log_sha256=suite.sha(stem.with_suffix('.log'))))


def check_run(folder, cases, kind):
    """Require a completed run of the fixed profiles used in the paper."""
    data = json.loads((folder / 'manifest.json').read_text())
    if data['kind'] != kind or data.get('end', 0) <= data['start']:
        raise ValueError(f'Expected a completed {kind} sweep in {folder}')
    if any(data[k] != v for k, v in inputs().items()):
        raise ValueError('Configuration or seed file differs from this checkout')
    if data['options']['trials'] != suite.N or data['cases'] != case_settings(cases):
        raise ValueError(f'Reports require the full paper grid with {suite.N} trials per case')
    if kind == 'encoding' and data['files'] != encoding_files(folder, cases):
        raise ValueError('Encoding files differ from the run manifest')
    for name in {catalog.backend(c) for c in cases}:
        info = data['binaries'][name]
        if info['build'] and info['build']['binary_sha256'] != info['binary_sha256']:
            raise ValueError(f'Inconsistent binary hash for {name}')
    return data
