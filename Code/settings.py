"""Select trusted benchmark cases and isolate the native CLI environment."""
import os
from pathlib import Path

from benchmarks import suite
from build import ROOT
from benchmarks.catalog import PROFILES, CONFIG, backend, projection_control


def profile(case):
    return case.get('variant', backend(case))


def environment(case, *, verifier=False, verifier_workers=1):
    env = {k: v for k, v in os.environ.items() if not k.startswith(suite.FILTER)}
    flags = case['environment'].copy()
    if verifier:
        keep = ('PCS_TENSOR_VERIFY', 'PCS_TERMINAL_LOOKUP', 'PROX_PROJECTED_WIDTH',
                'PROX_PROJECTED_TAP_BITS', 'PROX_EC28_BATCH_SETUP', 'PROX_EC28_FAST_SCALES')
        flags = {k: flags[k] for k in keep if k in flags}
        flags.update(PCS_WORKERS='1', RAYON_NUM_THREADS='1')
    flags['PCS_VERIFY_WORKERS'] = str(verifier_workers)
    env.update(flags)
    return env


def select_cases(code, variables, rate, all_cases=False):
    cases = suite.records()
    if not all_cases:
        denominator = int((rate or '1/4').split('/')[1])
        cases = [r for r in cases if (r['variables'], r['rate']) == (variables or 16, denominator)]
    return [r for r in cases if code in ('all', profile(r))]


def case_options(parser, *, encoding=False):
    """Common case filters and binary directory for benchmark and verifier CLIs."""
    cases = suite.records()
    parser.add_argument('--variables', type=int, choices=sorted({c['variables'] for c in cases}))
    rates = (map(int, CONFIG['encoding']['augmented_by_rate_denominator']) if encoding
             else {c['rate'] for c in cases})
    parser.add_argument('--rate', choices=[f'1/{d}' for d in sorted(rates)])
    parser.add_argument('--bin', type=Path, default=ROOT / 'build')


def execution_options(parser, *, encoding=False):
    case_options(parser, encoding=encoding)
    parser.add_argument('--show-setup', action='store_true',
                        help='Show per-stage setup times in ms and public table digests')
    parser.add_argument('--verifier-workers', type=int, choices=(1, 8), default=CONFIG['verifier_workers'],
                        help='Worker budget for verification (default 1)')
    parser.add_argument('--weight-bits', type=int, choices=(64, 128), default=CONFIG['projection_bits'],
                        help='Projected RS weight field degree. 128 uses the full-field list plans.')
    parser.add_argument('--fixed-queries', action='store_true',
                        help='Control run with 128-bit weights and archived 64-bit query counts')


def projection_case(base, weight_bits=64, fixed_queries=False):
    if weight_bits == 64 and not fixed_queries:
        return base
    if weight_bits != 128 or profile(base) != 'projected':
        raise ValueError('Use projected --weight-bits 128 for the full-field comparison')
    return projection_control(base, weight_bits, fixed_queries)
