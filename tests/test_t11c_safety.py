import unittest,tempfile
from pathlib import Path
import numpy as np
import torch
from t11c_arch import new_model,independent_counts
from t11c_run import join_scores,ptb_read,id_num,ptb_labels,ptb_metadata
from t11c_h3 import analyze,partition
from t11c_io import scope,write_csv
class Tests(unittest.TestCase):
    def test_counts(self):
        for m,n in independent_counts().items():
            model=new_model(m);self.assertEqual(sum(p.numel() for p in model.parameters()),n);model.eval()
            with torch.no_grad():self.assertEqual(tuple(model(torch.zeros(2,12,256)).shape),(2,2))
    def test_scope(self):
        with self.assertRaises(RuntimeError):scope(dict(record_id='x',split='test'),{'x'},{'x'})
        with self.assertRaises(RuntimeError):scope(dict(record_id='x',split='calibration'),{'y'},set())
    def test_ptb_test_block(self):
        with self.assertRaisesRegex(RuntimeError,'PTBXL_TEST_BLOCKED'):ptb_read(dict(record_id='10',split='test',fold=10),{'10'},{'10'},None)
    def test_join(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'s.csv';write_csv(p,[dict(record_id='a',category_v2='neither',s='0',p='.5')]);cal=[dict(record_id='a',category='neither')];self.assertEqual(join_scores(p,cal,{'a'},{'b'},{'M':('s','p')})['M'][0],0)
            with self.assertRaises(RuntimeError):join_scores(p,cal,{'a'},{'a'},{'M':('s','p')})
    def test_folds(self):
        y=np.repeat([0,1],53);f=partition(y,np.random.default_rng(20261126));self.assertEqual(len(set(np.concatenate(f))),106);self.assertTrue(all(len(set(y[i]))==2 for i in f))
    def test_h3_repro(self):
        rng=np.random.default_rng(23);n=400;a=(rng.random(n)<.2).astype(int);l=np.maximum(a,(rng.random(n)<.1).astype(int));s=rng.normal(size=n)+a*.8;v={'M3':s,'M4':s*.8};self.assertEqual(analyze(v,a,l,reps=3),analyze(v,a,l,reps=3))
    def test_bce_sum(self):
        z=torch.zeros(64,2);y=torch.zeros_like(z);self.assertAlmostEqual(float(torch.nn.functional.binary_cross_entropy_with_logits(z,y,reduction='sum')),128*np.log(2),places=4)
    def test_id(self):self.assertEqual(id_num('records500/00000/00001_hr'),1)
    def test_scp_four_categories(self):
        for codes,a,l in [("{}",0,0),("{'AFIB':100}",1,0),("{'AFLT':100}",0,1),("{'AFIB':100,'AFLT':100}",1,1)]:
            self.assertEqual(ptb_labels(dict(record_id='1',y_AF=str(a),y_AFAFL=str(a|l)),dict(scp_codes=codes)),(a,l))
    def test_scp_rejects_mismatch(self):
        with self.assertRaisesRegex(RuntimeError,'SCP_FROZEN_MISMATCH'):
            ptb_labels(dict(record_id='1',y_AF='1',y_AFAFL='1'),dict(scp_codes="{'AFLT':100}"))
    def test_scp_rejects_bad_literal(self):
        for s in ("not_a_literal", "['AFIB']", "{'AFIB':'100'}"):
            with self.assertRaisesRegex(RuntimeError,'SCP_(PARSE|SCHEMA)'):
                ptb_labels(dict(record_id='1',y_AF='1',y_AFAFL='1'),dict(scp_codes=s))
    def test_actual_schema_and_fold10_seal(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);raw=root/'raw';db=raw/'PTB-XL_v1.0.3';db.mkdir(parents=True);(root/'outputs/T03').mkdir(parents=True)
            rows=[];meta=[]
            for i,fold,a,l,code in [(1,1,1,1,"{'AFIB':100,'AFLT':100}"),(2,9,0,1,"{'AFLT':100}"),(3,10,0,0,'INVALID_TEST_CODE')]:
                path=f'records500/00000/{i:05d}_hr'
                rows.append(dict(ecg_id=i,patient_id=i,strat_fold=fold,split_role='test' if fold==10 else 'train',y_AF=a if fold!=10 else 'INVALID',y_AFAFL=a|l,filename_hr=path))
                meta.append(dict(ecg_id=i,strat_fold=fold,filename_hr=path,scp_codes=code))
                if fold!=10:
                    p=db/path;p.parent.mkdir(parents=True,exist_ok=True);p.with_suffix('.hea').touch();p.with_suffix('.dat').touch()
            write_csv(root/'outputs/T03/ptbxl_labels.csv',rows);write_csv(db/'ptbxl_database.csv',meta)
            t,v,f,_=ptb_metadata(root,raw)
            self.assertEqual((t[0]['af'],t[0]['afl'],v[0]['af'],v[0]['afl'],f),(1,1,0,1,{'3'}))
if __name__=='__main__':unittest.main()
