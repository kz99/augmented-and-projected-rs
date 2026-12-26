"""Regenerate Tables 1–8, Figure 1 and the numerical examples without timing any code."""
import argparse
from pathlib import Path

from benchmarks import catalog, parameters
from benchmarks.paper import audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path, help='New directory for all reports')
    parser.add_argument('--measurements', type=Path, help='Complete PCS sweep (default: archive)')
    parser.add_argument('--encoding', type=Path, help='Complete encoder sweep (default: archive)')
    parser.add_argument('--jobs', type=int, default=4, help='Parallel PRS calculations')
    args = parser.parse_args()
    if args.out.exists() or args.jobs < 1:
        parser.error('Use a new directory and at least one worker')
    audit.verify_archive(catalog.HERE.parent, args.out / 'pcs', measurements=args.measurements,
                         computed=audit.recorded_lists())
    parameters.generate(args.out / 'encoding', jobs=args.jobs,
                        encoding=args.encoding or catalog.ENCODING_ARCHIVE)


if __name__ == '__main__':
    main()
