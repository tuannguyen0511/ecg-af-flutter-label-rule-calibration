"""Synthetic ID, freeze writer, label-mapping and scope checks. No waveform reads."""
import csv,hashlib,io,json,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from t09_common import stable_write,unique_map,sha,read_csv,load_splits,PROJECT,score_fields
from t09_analyze import metadata_for_t05

class TestT09Glue(unittest.TestCase):
    def test_write_once_and_verify_only(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'artifact.csv'
            self.assertEqual(stable_write(p,b'abc'),'CREATED')
            self.assertEqual(stable_write(p,b'abc',verify_only=True),'IDENTICAL')
            with self.assertRaises(RuntimeError):stable_write(p,b'changed')
            with self.assertRaises(RuntimeError):stable_write(Path(d)/'missing.csv',b'a',verify_only=True)
    def test_duplicate_and_empty_ids_rejected(self):
        with self.assertRaises(RuntimeError):unique_map([{'record_id':'x'},{'record_id':'x'}])
        with self.assertRaises(RuntimeError):unique_map([{'record_id':''}])
    def test_mapping_no_label_swap(self):
        inp={'one':dict(record_id='one',sex='F',category='both',y_AF='1',y_ALL='1'),
             'two':dict(record_id='two',sex='M',category='AFL_only',y_AF='0',y_ALL='1')}
        got=metadata_for_t05(inp)
        self.assertEqual(got['one']['af_rule_AF'],'1')
        self.assertEqual(got['one']['af_rule_AFAFL'],'1')
        self.assertEqual(got['two']['af_rule_AF'],'0')
        self.assertEqual(got['two']['af_rule_AFAFL'],'1')
    def test_nonoverlapping_cohort_split_and_both(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);folder=root/'outputs/T08';folder.mkdir(parents=True)
            for co in ('sph','georgia'):
                with (folder/f'split_{co}.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=['record_id','split','category','y_AF','y_ALL','afl','sex'])
                    w.writeheader();w.writerow(dict(record_id='a',split='calibration',category='both',y_AF=1,y_ALL=1,afl=1,sex='F'))
                    w.writerow(dict(record_id='b',split='test',category='AFL_only',y_AF=0,y_ALL=1,afl=1,sex='M'))
                parts=load_splits(root,co.upper())
                self.assertEqual(set(parts['test']),{'b'})
                self.assertEqual(parts['calibration']['a']['y_AF'],'1')
    def test_sha_deterministic(self):
        self.assertEqual(sha(b'abc'),hashlib.sha256(b'abc').hexdigest())
        self.assertEqual(len(score_fields()),11)

if __name__=='__main__':unittest.main()
