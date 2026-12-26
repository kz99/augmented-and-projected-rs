"""Reporting and certificate regressions that require no new benchmark timings."""
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from benchmarks import catalog, parameters, provenance, suite
from benchmarks.paper.finite import UNIT, minimum_agreement


class Parameters(unittest.TestCase):
    def test_strict_predecessor_and_smallest_cap(self):
        # Thresholds of exactly 1/4 at caps one and two.
        bounds = [0, 0, UNIT // 2, 5 * UNIT // 4]
        self.assertEqual(minimum_agreement(bounds, 10_000), (7501, 1))
        self.assertEqual(minimum_agreement(bounds, 4096), (3073, 1))
        bounds[2] -= 1
        self.assertEqual(minimum_agreement(bounds, 10_000), (7500, 1))

    def test_uniform_and_example(self):
        rows = parameters.augmented_grid() + [parameters.augmented_example()]
        self.assertEqual(len(rows), 19)
        self.assertEqual(rows[-1]['list_bits'], 521)
        self.assertEqual(rows[-1]['Z'][0], 17021)
        self.assertEqual(rows[-1]['r'], 230)
        for row in rows:
            self.assertEqual(len(row['Z']), row['r']-1)
            self.assertTrue(all(0 <= z <= row['A']-j for j, z in enumerate(row['Z'], 1)))
            self.assertLessEqual(max(row['required_bits_scaled']), row['list_bits']*row['unit'])


class FreshReports(unittest.TestCase):
    def test_encoding_requires_complete_unchanged_sweep(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / 'run'
            shutil.copytree(catalog.ENCODING_ARCHIVE, root)
            cases = list(catalog.encoder_cases())
            binaries = {catalog.backend(c): dict(build=None) for c in cases}
            data = dict(kind='encoding', start=1, cases=provenance.case_settings(cases),
                        options=dict(trials=suite.N), binaries=binaries,
                        files=provenance.encoding_files(root, cases), **provenance.inputs())
            provenance.save(root / 'manifest.json', data)
            with self.assertRaisesRegex(ValueError, 'completed'):
                provenance.check_run(root, cases, 'encoding')
            provenance.finish(root, data)
            provenance.check_run(root, cases, 'encoding')
            with (root / 'r4.csv').open('a') as stream:
                stream.write('\n')
            with self.assertRaisesRegex(ValueError, 'files differ'):
                provenance.check_run(root, cases, 'encoding')

    def test_selects_measurements_and_rejects_damaged_records(self):
        # Use archived transcripts as fixtures with deliberately different times.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw = root / 'raw'
            shutil.copytree(suite.PAPER / 'raw', raw)
            cases = catalog.records()
            binaries = {}
            for c in cases:
                meta = json.loads((raw / suite.name(c)).with_suffix('.json').read_text())
                binaries[catalog.backend(c)] = dict(binary_sha256=meta['binary_sha256'], build=None)
            options = dict(trials=15, verifier_workers=1, random_setup=False, weight_bits=64,
                           fixed_queries=False)
            provenance.save(root / 'manifest.json', dict(kind='pcs', start=0, end=10**11,
                            cases=provenance.case_settings(cases), binaries=binaries,
                            options=options, **provenance.inputs()))
            stem = raw / 'optimized/projected-opt-16-4'
            path = stem.with_suffix('.csv')
            rows = list(csv.DictReader(path.read_text().splitlines()))
            for row in rows:
                row.update(commit_ms='1.25', open_ms='2.5')
            suite.save(path, rows)
            metadata = stem.with_suffix('.json')
            provenance.save(metadata, dict(json.loads(metadata.read_text()), raw_sha256=suite.sha(path)))
            cmd = [sys.executable, '-B', str(suite.PAPER / 'audit.py'), '--quick',
                   '--measurements', str(root), '--out']
            report = root / 'report'
            subprocess.run([*cmd, report], check=True, capture_output=True)
            self.assertIn('3.75 &', (report / 'table-rows.tex').read_text())
            self.assertIn('3.7500000,', (report / 'pcs-pareto-100.tex').read_text())
            path.write_text(path.read_text() + '\n')
            bad = subprocess.run([*cmd, root / 'bad'], capture_output=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertFalse((root / 'bad').exists())


if __name__ == '__main__':
    unittest.main()
