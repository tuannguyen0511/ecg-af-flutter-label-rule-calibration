import sys,unittest,hashlib,tempfile,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from t05_common import test_id_list,stable_write,sha_file,sha_bytes,csv_blob,parse_kv
from t05_score_once import collect_test,FIELDS
from t05_statistics import create_frame

class T05Safety(unittest.TestCase):
    def test_stable_write_rejects_mutations(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.csv';self.assertEqual(stable_write(p,b'a\n'),'CREATED')
            self.assertEqual(stable_write(p,b'a\n'),'REUSED')
            with self.assertRaises(RuntimeError):stable_write(p,b'changed')
    def test_split_list_4895_disjoint(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out=root/'outputs/T04';out.mkdir(parents=True)
            with (out/'a4_split_manifest.csv').open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['record_id','set_type','split_a4'])
                for i in range(4895):w.writerow([f'c{i:05}','a4_primary','calibration'])
                for i in range(4895):w.writerow([f't{i:05}','a4_primary','test'])
            test,cal=test_id_list(root)
            self.assertEqual(len(test),4895);self.assertEqual(len(cal),4895)
            self.assertFalse(set(test)&set(cal))
    def test_score_payload_has_no_labels(self):
        self.assertNotIn('af_rule_AF',FIELDS);self.assertNotIn('sex',FIELDS)
    def test_score_set_mismatch_hard_fail(self):
        with self.assertRaises(RuntimeError):create_frame({'record1':{'af_rule_AF':'1'}},{})
    def test_receipt_kv_duplicate_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'a.txt';path.write_text('A=1\nA=2\n')
            with self.assertRaises(RuntimeError):parse_kv(path)

if __name__=='__main__':unittest.main()
