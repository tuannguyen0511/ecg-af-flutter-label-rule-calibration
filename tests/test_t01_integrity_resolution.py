"""Regression tests for LSAS repeated RECORDS basename resolution (no real data)."""
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from t01_integrity import resolve_manifest, verify_manifest

ROOT = 'a-large-scale-12-lead-electrocardiogram-database-for-arrhythmia-study-1.0.0'


class TestIntegrityResolution(unittest.TestCase):
    def test_top_level_records_wins_over_nested_records(self):
        entries = [
            Path(ROOT) / 'RECORDS',
            Path(ROOT) / 'WFDBRecords/01/010/RECORDS',
            Path(ROOT) / 'WFDBRecords/01/011/RECORDS',
        ]
        expected = {'RECORDS': 'a'*64, 'WFDBRecords/01/010/RECORDS': 'b'*64}
        resolved, missing, ambiguous, unlisted = resolve_manifest(expected, entries, entries)
        self.assertEqual(resolved['RECORDS'], entries[0])
        self.assertEqual(resolved['WFDBRecords/01/010/RECORDS'], entries[1])
        self.assertEqual((missing, ambiguous), ([], []))
        self.assertEqual(unlisted, [entries[2]])

    def test_repeated_basename_without_authoritative_path_stays_ambiguous(self):
        entries = [Path(ROOT)/'nested/a/RECORDS', Path(ROOT)/'nested/b/RECORDS']
        resolved, missing, ambiguous, _ = resolve_manifest({'RECORDS': 'a'*64}, entries, entries)
        self.assertFalse(resolved)
        self.assertEqual(missing, [])
        self.assertEqual(len(ambiguous), 1)
        self.assertEqual(ambiguous[0][0], 'RECORDS')

    def test_direct_path_priority_over_root_anchoring(self):
        paths = [Path('RECORDS'), Path(ROOT)/'RECORDS', Path(ROOT)/'sub/RECORDS']
        resolved, missing, ambiguous, _ = resolve_manifest({'RECORDS': 'a'*64}, paths, paths[1:])
        self.assertEqual(resolved['RECORDS'], Path('RECORDS'))
        self.assertEqual((missing, ambiguous), ([], []))

    def test_wrong_checksum_stays_mismatch_even_if_other_basename_matches(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            a = Path(ROOT)/'RECORDS'; b = Path(ROOT)/'nested/RECORDS'
            for p, content in [(a, b'wrong'), (b, b'correct')]:
                (root/p).parent.mkdir(parents=True, exist_ok=True)
                (root/p).write_bytes(content)
            manifest = {'RECORDS': hashlib.sha256(b'correct').hexdigest()}
            archived = [(None, a), (None, b)]
            outcome = verify_manifest(manifest, root, archived)
            self.assertEqual(outcome['ok'], 0)
            self.assertEqual(len(outcome['mismatch']), 1)
            self.assertEqual(outcome['missing'], [])
            self.assertEqual(outcome['ambiguous'], [])


if __name__ == '__main__':
    unittest.main()
