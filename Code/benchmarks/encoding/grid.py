"""Keep one encoder per code resident. Only the selected encoder runs a trial."""
from contextlib import ExitStack
from itertools import groupby
import fcntl
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from benchmarks import catalog, provenance, suite
from settings import backend, environment
from .report import regenerate


def start(stack, case, binaries, output, weights, seeds):
    suite.prepare(weights, case)
    plan = output / 'plans' / case['plan']
    plan.write_text(case['schedule'].render())
    env = environment(case)
    env.update(PCS_SHARED_SEEDS='\n'.join(seeds), PCS_WEIGHTS=str(weights))
    name = suite.name(case)
    path = output / 'logs' / (name + '.log')
    log = stack.enter_context(path.open('w'))
    command = [binaries / backend(case), '--encoding', plan, str(len(seeds) - 1)]
    proc = stack.enter_context(subprocess.Popen(
        command, env=env, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log))
    stack.callback(proc.terminate)
    if proc.stdout.readline().strip() != 'ready':
        raise RuntimeError(f'{name} failed its warmup. See {path}')
    return name, proc


def run_rate(cases, binaries, output, seeds):
    rows = []
    with TemporaryDirectory(prefix='encoder-weights-') as weights, ExitStack() as stack:
        tasks = [start(stack, case, binaries, output, Path(weights), seeds) for case in cases]
        for trial in range(1, len(seeds)):
            offset = 3 * (trial - 1) % len(tasks)
            for position, (name, proc) in enumerate(tasks[offset:] + tasks[:offset], 1):
                proc.stdin.write(f'{trial}\n')
                proc.stdin.flush()
                result = proc.stdout.readline().strip().split(',')
                if len(result) != 3 or int(result[0]) != trial:
                    raise RuntimeError(f'{name} failed trial {trial}. See {output / "logs"}')
                rows.append(dict(key=name, trial=trial, position=position,
                                 hash_first=result[1], encode_ms=result[2]))
        for name, proc in tasks:
            if proc.wait(timeout=30):
                raise RuntimeError(f'{name} failed. See {output / "logs"}')
    return rows


def run_grid(binaries, output, *, only_rate=None):
    output.mkdir(parents=True, exist_ok=False)
    (output / 'plans').mkdir()
    (output / 'logs').mkdir()
    seeds = suite.seeds(catalog.CONFIG['encoding']['seed_variables'])
    with open('/tmp/prox-rs-timing.lock', 'a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        grid = list(catalog.encoder_cases(only_rate))
        manifest = provenance.start(output, binaries, grid, 'encoding', trials=suite.N)
        for rate, cases in groupby(grid, key=lambda c: c['rate']):
            rows = run_rate(list(cases), binaries, output, seeds)
            suite.save(output / f'r{rate}.csv', rows)
            print(f'Finished encoding at rate 1/{rate}.', flush=True)
    regenerate(output, only_rate=only_rate)
    manifest['files'] = provenance.encoding_files(output, grid)
    provenance.finish(output, manifest)
