"""Tests for the strictly read-only T05 pre-freeze input audit."""
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import t05_preflight as mod

class PreFreezeTest(unittest.TestCase):
    def test_manifest_positive(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            (folder/'a.csv').write_bytes(b'heading\nvalue\n')
            h=mod.sha(folder/'a.csv')
            (folder/'MANIFEST.sha256').write_text(f'{h}  a.csv\n',encoding='ascii')
            self.assertEqual(mod.verify_manifest(folder, necessary=('a.csv',)),{'a.csv':h})
    def test_manifest_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            (folder/'a.csv').write_bytes(b'original')
            (folder/'MANIFEST.sha256').write_text('0'*64+'  a.csv\n',encoding='ascii')
            with self.assertRaisesRegex(RuntimeError,'MANIFEST_FILE_MISMATCH'):
                mod.verify_manifest(folder)
    def test_a5_header_extraction(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'protocol.md').write_text('# A4\nolder\n\n## AMENDMENT A5: Analysis\nE = spec\nB=2000\n### groups\nfoo\n## AMENDMENT A6\nnew\n')
            out=mod.extract_a5(p)
            self.assertEqual(len(out),1)
            self.assertIn('E = spec',out[0]['excerpt'])
            self.assertIn('### groups',out[0]['excerpt'])
            self.assertNotIn('AMENDMENT A6',out[0]['excerpt'])
    def test_missing_a5_never_invented(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'protocol.md').write_text('# AMENDMENT A4\nNo next plan.')
            self.assertEqual(mod.extract_a5(p),[])
    def test_csv_only_header(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'scores.csv'
            p.write_text('record_id,M3_AF_logit\nSECRET_TEST_ID,99999\n')
            self.assertEqual(mod.csv_schema(p,{'record_id','M3_AF_logit'}),['record_id','M3_AF_logit'])
    def test_gates_freeze_prior_to_manifest_checks(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d)/mod.PROJECT
            (r/'outputs/T05').mkdir(parents=True)
            (r/'outputs/T05/scores_lsas_test.csv').write_text('record_id\n')
            with self.assertRaisesRegex(RuntimeError,'T05_PREVIOUS_FREEZE_OR_TEST_EXISTS_NO_REOPEN'):
                mod.preflight(r)

if __name__=='__main__':unittest.main()
