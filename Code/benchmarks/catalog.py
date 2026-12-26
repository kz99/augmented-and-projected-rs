"""Expand the named benchmark settings into v1 plans and public weight recipes."""
import json
from pathlib import Path

if __package__:
    from .plan import Plan, RoundParameters
else:
    from plan import Plan, RoundParameters

HERE = Path(__file__).resolve().parent
PAPER = HERE / 'paper'
ENCODING_ARCHIVE = HERE / 'encoding' / 'rotated'
CONFIG = json.loads((HERE / 'config.json').read_text())
N = CONFIG['trials']
OPTIMIZED = 'projected-opt'
CODES = {'elliptic': 'Elliptic Aug. RS', 'projected': 'Proj. RS', 'scalar-johnson-ood': 'RS'}
PROFILES = ('rs', 'elliptic', 'projected', OPTIMIZED)
FAMILY = {'rs': 'scalar-johnson-ood', 'elliptic': 'elliptic', 'projected': 'projected-self'}
# Translate settings once at the boundary with the existing native clients.
FLAGS = {
    'terminal_lookup': 'PCS_TERMINAL_LOOKUP',
    'tensor_verify': 'PCS_TENSOR_VERIFY',
    'paired_windows': 'PROX_AUG_PROVER_PREPROCESS',
    'split_rs': 'PROX_SCALAR_SPLIT',
    'projection_strips': 'PROX_PROJECTION_STRIPS',
    'tree_block': 'PROX_TREE',
    'window_tile': 'PROX_EC20_WINDOWS',
}


def backend(case):
    """Name of the executable shared by all variants of this protocol."""
    return 'rs' if case['protocol'] == 'scalar-johnson-ood' else case['protocol']


def log2(n):
    if n <= 0 or n & (n - 1):
        raise ValueError(f'Expected a power of two, got {n}')
    return n.bit_length() - 1


def tuning(options):
    env = dict(PCS_WORKERS=str(CONFIG['workers']), RAYON_NUM_THREADS='1',
               PCS_VERIFY_WORKERS=str(CONFIG['verifier_workers']),
               PROX_EC28_BATCH_SETUP='1', PROX_EC28_FAST_SCALES='1')
    for key, value in options.items():
        if value is not False:
            env[FLAGS[key]] = str(int(value))
    return env


def stage(k, spec):
    fold_bits = log2(CONFIG['fold'])
    den = spec['rate_denominator']
    return RoundParameters(
        fold_bits, log2(den), k, k * den,
        spec.get('checks', 0), spec.get('spacing', 0), spec.get('window', 0),
        spec.get('stride', 1), spec['list_bits'], spec.get('dimension', 0),
        spec['ood'], 0, spec['queries'], spec['agreement'], (0,) * fold_bits)


def table(s, width, bits):
    if width:
        name = f'taps-{s.k}-{s.n}-{width}-{bits}.bin'
        return dict(name=name, prefix=f'pcs/self-switch/v1/{name}/', chunk=1 << 21,
                    size=s.n * (width - 1) * (bits // 8))
    tag = f'{s.k}-{s.n}-{s.checks}-{s.stride}-{s.window}'
    return dict(name=tag + '.bin', prefix='PCS benchmark setup / v1 / ' + tag,
                chunk=1 << 20, size=s.checks * s.window * 16)


def assemble(profile, variables, rounds, options, bits):
    """Derive k, n, plan text and weight files from a single sequence of rounds."""
    backend = 'projected' if profile == OPTIMIZED else profile
    family = FAMILY[backend]
    protocol = 'scalar-johnson-ood' if backend == 'rs' else backend
    k = 1 << variables
    stages, widths, fixtures = [], [], []
    for spec in rounds:
        k, remainder = divmod(k, CONFIG['fold'])
        if remainder or k == 0:
            raise ValueError('Nonintegral fold')
        s = stage(k, spec)
        stages.append(s)
        width = spec.get('width')
        if bool(width) != (backend == 'projected') or bool(s.checks) != (backend == 'elliptic'):
            raise ValueError(f'Code parameters do not match {profile}')
        if width:
            widths.append(width)
        if s.checks or width:
            fixtures.append(table(s, width, bits))
    plan = Plan(family, variables, stages[0].log_rate, tuple(stages))
    env = tuning(options)
    if widths:
        compact = widths[:1] if len(set(widths)) == 1 else widths
        env.update(PROX_PROJECTED_WIDTH='/'.join(map(str, compact)),
                   PROX_PROJECTED_TAP_BITS=str(bits))
    rate = 1 << plan.initial_log_rate
    case = dict(variables=variables, rate=rate, workers=CONFIG['workers'], protocol=protocol,
                family=family, environment=env, fixtures=fixtures, schedule=plan,
                plan=f'{protocol}-{variables}-{rate}.tsv')
    if profile == OPTIMIZED:
        case.update(variant=profile, plan=f'optimized/{profile}-{variables}-{rate}.tsv')
    return case


def pcs_case(spec, bits=None, fixed=False):
    profile = spec['profile']
    bits = CONFIG['projection_bits'] if bits is None else bits
    full = profile == 'projected' and bits == 128 and not fixed
    rounds = [dict(row, **row['full_field']) if full else row for row in spec['rounds']]
    case = assemble(profile, spec['variables'], rounds, spec['tuning'], bits)
    if case['schedule'].rounds[-1].k != CONFIG['terminal']:
        raise ValueError(f"Wrong terminal length in {case['plan']}")
    if full:
        case['plan'] = 'weights128/' + case['plan']
    return case


def records():
    return [pcs_case(s) for s in CONFIG['pcs']]


def projection_control(base, bits, fixed):
    spec, = (s for s in CONFIG['pcs'] if s['profile'] == 'projected'
             and s['variables'] == base['variables']
             and s['rounds'][0]['rate_denominator'] == base['rate'])
    return pcs_case(spec, bits, fixed)


def projection_widths(case):
    raw = case['environment']['PROX_PROJECTED_WIDTH']
    widths = tuple(map(int, raw.split('/')))
    count = len(case['schedule'].rounds)
    if len(widths) == 1:
        return widths * count
    if len(widths) != count:
        raise ValueError('Expected one width per projected round')
    return widths


def encoder_cases(only_rate=None):
    """Use the same round builder, options and table recipes for the encoding grid."""
    grid = CONFIG['encoding']
    n = grid['blocklength']
    source = grid['tuning_source']
    options = {s['profile']: s['tuning'] for s in CONFIG['pcs']
               if s['variables'] == source['variables']
               and s['rounds'][0]['rate_denominator'] == source['rate_denominator']}
    for rate, windows in grid['augmented_by_rate_denominator'].items():
        den = int(rate)
        if only_rate is not None and den != only_rate:
            continue
        k = n // den
        variables = log2(k * CONFIG['fold'])
        # V1 has mandatory claim metadata. The encoder consumes only the geometry.
        base = dict(rate_denominator=den, list_bits=0, ood=1, queries=1, agreement=1)
        def make(profile, code, spec, width=0, bits=64):
            case = assemble(profile, variables, [spec], options[profile], bits)
            name = f'r{den}-{code}' + (f'-w{width}' if width else '')
            return dict(case, code=code, width=width, plan=name + '.tsv',
                        weight_bits=bits if profile == 'projected' else None)
        yield make('rs', 'RS', base)
        for window in windows:
            d, w = window['spacing'], window['width']
            h = n // d
            spec = dict(base, spacing=d, window=w, checks=h, stride=max(k // h, 1), dimension=w - d + 1)
            yield make('elliptic', 'EC-ARS', spec, w)
        for w in grid['widths']:
            for bits in grid['projection_bits']:
                yield make('projected', f'PRS-{bits}', dict(base, width=w), w, bits)


def check_plans():
    """Compare generated bytes with independent snapshots, including the 128-bit controls."""
    cases = records()
    controls = [projection_control(c, 128, False) for c in cases
                if c['protocol'] == 'projected' and 'variant' not in c]
    grid = list(encoder_cases())
    for folder, items in [(PAPER / 'plans', cases + controls),
                          (ENCODING_ARCHIVE / 'plans', grid)]:
        for case in items:
            path = folder / case['plan']
            if path.read_bytes() != case['schedule'].render().encode():
                raise ValueError(f'Schedule changed for {path}')
    print(f'Checked {len(cases)} PCS, {len(controls)} control and {len(grid)} encoder plans.')


if __name__ == '__main__':
    check_plans()
