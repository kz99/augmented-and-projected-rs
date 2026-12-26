"""Recompute the numerical columns of Tables 6–8 and the introductory examples."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from . import catalog, provenance, suite
from .encoding import augmented, report
from .paper import finite

MIN_N = 1 << 12
GRID = 10_000


def projected(params):
    """Evaluate the PRS recurrence at n, then round on the paper's decimal grid."""
    n, rate, width, bits = params
    k = n // rate
    bounds = finite.excess_bounds(n, k, width, bits)
    agreement, cap = finite.minimum_agreement(bounds, GRID)
    margin = agreement * (cap + 1) * finite.UNIT - GRID * (finite.UNIT + bounds[cap + 1])
    return dict(n=n, k=k, width=width, weight_bits=bits, unit=finite.UNIT,
                B2_upper=bounds[2], B_upper=bounds[cap + 1], radius_grid=GRID - agreement,
                list_cap=cap, bounds=bounds[1:], strict_margin=margin)


def projected_grid(jobs):
    tasks = [(MIN_N, c['rate'], c['width'], c['weight_bits'])
             for c in catalog.encoder_cases() if c['protocol'] == 'projected']
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        return sorted(pool.map(projected, tasks), key=lambda row: row['weight_bits'])


def augmented_row(n, k, h, spacing, width, *, example=False):
    row = augmented.certificate(n, k, h, spacing, width, example=example)
    row['radius_grid'] = GRID * (n - row['A']) // n
    return row


def augmented_grid():
    rows = []
    for case in catalog.encoder_cases():
        if case['protocol'] == 'elliptic':
            stage, = case['schedule'].rounds
            rows.append(augmented_row(MIN_N, MIN_N // case['rate'], MIN_N // stage.spacing,
                                      stage.spacing, stage.window))
    return rows


def augmented_example():
    return augmented_row(1 << 16, 1 << 14, 851, 77, 306, example=True)


def display(row):
    """The CSV retains both the proof dimensions and the table's precision."""
    ars = 'h' in row
    return dict(code='EC-ARS' if ars else f"PRS-{row['weight_bits']}",
                rate=f"1/{row['n']//row['k']}", n=row['n'], k=row['k'],
                h=row.get('h', ''), spacing=row.get('spacing', ''), width=row['width'],
                hw_over_n=ratio(row) if ars else '', A=row.get('A', ''), r=row.get('r', ''),
                weight_bits=row.get('weight_bits', augmented.BITS),
                radius_pct=f"{row['radius_grid']//100}.{row['radius_grid']%100:02d}",
                list_bits=row.get('list_bits', ''), list_cap=row.get('list_cap', ''))


def ratio(row):
    v = Decimal(row['h'] * row['width']) / row['n']
    return str(v.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))


def cells(row):
    head = [r"\(" + row['rate'] + r"\)"]
    if row['code'] == 'EC-ARS':
        head.extend([row['spacing'], row['width'], row['hw_over_n']])
    else:
        head.append(row['width'])
    return list(map(str, head + [r"\(" + row['radius_pct'] + r"\%\)",
                               row['list_bits'] or row['list_cap']]))


def check_paper(path, rows, examples):
    """Check the manuscript only after computing the results independently."""
    text = '\n'.join(line for line in path.read_text().splitlines()
                     if not line.lstrip().startswith('%'))
    for code, label in [('EC-ARS', 'elliptic-codes'), ('PRS-64', 'projected-codes'),
                        ('PRS-128', 'projected-codes-128')]:
        table = text.split(r'\label{tab:' + label + '}')[0].rsplit(r'\begin{tabular}', 1)[-1]
        actual = [line.split(' & ')[:-2] for line in table.splitlines() if line.startswith(r'\(1/')]
        expected = [cells(r) for r in rows if r['code'] == code]
        if len(actual) != len(expected):
            raise ValueError(f'{label}: expected {len(expected)} rows, found {len(actual)}')
        for i, (given, computed) in enumerate(zip(actual, expected), 1):
            if given != computed:
                raise ValueError(f'{label} row {i}: manuscript {given}, calculated {computed}')
    abstract = text.split(r'\end{abstract}')[0].split(r'\begin{abstract}')[-1]
    for r in examples:
        # The abstract rounds the certified radius down to one decimal place.
        radius = r['radius_pct'][:-1]
        cap = f"2^{{{r['list_bits']}}}" if r['list_bits'] else str(r['list_cap'])
        if rf'\({radius}\%\) with list size at most \({cap}\)' not in abstract:
            raise ValueError(f'Check the introductory {r["code"]} example against the abstract')
    print('Matched all 54 numerical rows and both abstract examples.')


def timed_tables(folder, out, rows):
    """Join raw medians to the mathematical grid by family, rate and width."""
    times = report.regenerate(folder, out)

    def key(row):
        return row['code'], row['rate'], row['width']

    by_code = {key(row): row for row in times}
    lines = {}
    for row in rows:
        timing = by_code.pop(key(row))
        assert str(timing['spacing']) == str(row['spacing'])
        tail = [f"{timing['encoding_ms']:.2f}", rf"\({timing['relative_to_rs']:.2f}\times\)"]
        lines.setdefault(row['code'], []).append(' & '.join(cells(row) + tail) + r' \\')
    assert not by_code
    for code, table in lines.items():
        (out / f'{code}.tex').write_text('\n'.join(table) + '\n')


def generate(out, *, jobs, paper=None, encoding=None):
    """Generate certificates independently of timings and optional manuscript checks."""
    manifest = None
    if encoding and encoding.resolve() != catalog.ENCODING_ARCHIVE.resolve():
        manifest = provenance.check_run(encoding, list(catalog.encoder_cases()), 'encoding')

    grid = augmented_grid() + projected_grid(jobs)
    examples = [augmented_example(), projected((1 << 16, 4, 24, 128))]
    rows = [display(r) for r in grid]
    example_rows = [display(r) for r in examples]
    assert len(rows) == 54
    if paper:
        check_paper(paper, rows, example_rows)
    out.mkdir(parents=True, exist_ok=False)
    suite.save(out / 'parameters.csv', rows)
    suite.save(out / 'examples.csv', example_rows)
    provenance.save(out / 'certificates.json', dict(radius_scale=GRID, grid=grid, examples=examples))
    if encoding:
        timed_tables(encoding, out, rows)
    if manifest:
        provenance.save(out / 'manifest.json', manifest)
    print(f'Regenerated {len(rows)} parameter rows and two examples in {out}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='New destination directory')
    parser.add_argument('--jobs', type=int, default=4, help='Parallel PRS calculations')
    parser.add_argument('--check-paper', type=Path, help='Also compare against a manuscript TeX file')
    parser.add_argument('--encoding', type=Path, help='Also combine with a complete encoding sweep')
    args = parser.parse_args()
    if args.out.exists() or args.jobs < 1:
        parser.error('Use a new output directory and at least one worker')
    catalog.check_plans()
    generate(args.out, jobs=args.jobs, paper=args.check_paper, encoding=args.encoding)


if __name__ == '__main__':
    main()
