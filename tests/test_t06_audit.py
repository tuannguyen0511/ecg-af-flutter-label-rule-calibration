import sys,unittest,tempfile,csv,io
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from t06_audit import auc,group_of,make_blobs,load_part1
from t06_common import csv_bytes

class TestA4Audit(unittest.TestCase):
    def test_auc_direction_and_ties(self):
        self.assertEqual(auc([1.,2.],[0.,0.]),1.0)
        self.assertEqual(auc([0.,0.],[1.,2.]),0.0)
        self.assertEqual(auc([1.,1.],[1.,1.]),0.5)
        self.assertAlmostEqual(auc([1,2],[2,3])+auc([2,3],[1,2]),1.0)
    def test_group_definitions(self):
        def r(c,b,dx):return {'category_v2':c,'batch_1':b,'dx_codes':dx}
        self.assertEqual(group_of(r('AF_only','02','164889003'),'calibration'),'G1')
        self.assertEqual(group_of(r('AFL_only','02','164890007'),'calibration'),'G2')
        self.assertEqual(group_of(r('AFL_only','18','164890007'),'audit'),'G3')
        self.assertEqual(group_of(r('neither','03',''),'calibration'),'G4')
        self.assertEqual(group_of(r('neither','31',''),'audit'),'G5')
        self.assertIsNone(group_of(r('AF_only','02','164889003'),'audit'))
        self.assertIsNone(group_of(r('neither','31',''),'calibration'))
    def test_synthetic_auc_reproducible(self):
        def entry(role,category,b,dx,af,aflt):
            return (role,{'batch_1':b,'category_v2':category,'dx_codes':dx},
                    {'M1_AF':af,'M2_AF':af,'M3_AF':af,'M3_AFLT':aflt})
        records={
            'c1':entry('calibration','AF_only','01','164889003',3,0),
            'c2':entry('calibration','AFL_only','01','164890007',0.4,2),
            'c3':entry('calibration','neither','01','',-2,-1),
            'a1':entry('audit','AFL_only','11','164890007',2.3,1),
            'a2':entry('audit','neither','12','',-3,-2)}
        thr={'M1':0.,'M2':0.,'M3':0.}
        blobs1,_,_=make_blobs(records,thr,bootstrap_n=25)
        blobs2,_,_=make_blobs(records,thr,bootstrap_n=25)
        self.assertEqual(blobs1,blobs2)
        self.assertIn('G3',blobs1['a4_audit_pairwise_auroc.csv'].decode('utf-8'))
        self.assertIn('M3,AFLT',blobs1['a4_audit_group_summary.csv'].decode('utf-8'))
    def test_test_id_fails_before_part1_stats(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for step in ('T02','T04'):(root/'outputs'/step).mkdir(parents=True)
            entries=[]
            for i in range(4895):
                entries.append(dict(record_id=f'C{i:04d}',set_type='a4_primary',split_a4='calibration',batch_1='01',category_v2='neither'))
                entries.append(dict(record_id=f'T{i:04d}',set_type='a4_primary',split_a4='test',batch_1='01',category_v2='neither'))
            entries.append(dict(record_id='A0000',set_type='a4_audit',split_a4='',batch_1='11',category_v2='neither'))
            (root/'outputs/T04/a4_split_manifest.csv').write_bytes(csv_bytes(list(entries[0]),entries))
            labels=[dict(record_id=f'C{i:04d}',dx_codes='',category_v2='neither',batch_1='01') for i in range(4895)]
            labels.append(dict(record_id='A0000',dx_codes='',category_v2='neither',batch_1='11'))
            (root/'outputs/T02/lsas_labels_v2.csv').write_bytes(csv_bytes(list(labels[0]),labels))
            def score(rid,b):return dict(record_id=rid,batch_1=b,category_v2='neither',
                M1_AF_logit='0.1',M2_AF_logit='0.2',M3_AF_logit='0.3',M3_AFLT_logit='0.4')
            cal=[score(f'C{i:04d}','01') for i in range(4895)]
            audit=[score('A0000','11')]
            (root/'outputs/T04/scores_lsas_calibration.csv').write_bytes(csv_bytes(list(cal[0]),cal))
            (root/'outputs/T04/scores_lsas_audit.csv').write_bytes(csv_bytes(list(audit[0]),audit))
            good,seal=load_part1(root)
            self.assertEqual(len(good),4896)
            self.assertEqual(len(seal),4895)
            # Inject a test record into score file; cannot reach any model/statistic.
            cal[-1]=score('T0000','01')
            (root/'outputs/T04/scores_lsas_calibration.csv').write_bytes(csv_bytes(list(cal[0]),cal))
            with self.assertRaisesRegex(RuntimeError,'T06_SCORE_PARTITION_MISMATCH'):
                load_part1(root)

if __name__=='__main__':unittest.main()
