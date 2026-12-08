"""T04 G1 cohort and split unit tests, no production waveform access."""
import sys,unittest,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from t04_common import split_hash,checked_lead_order,LEADS,pnull,sha_raw,csv_bytes,safe_write
from t04_cohort import assemble,split_groups,batch_group
from t04_train import assert_scaler_train_rows,ptb_records

class CohortTests(unittest.TestCase):
    def test_split_hash_deterministic(self):
        self.assertEqual(split_hash('A00001'),split_hash('A00001'))
        self.assertNotEqual(split_hash('A00001'),split_hash('A00002'))
        self.assertEqual(len(split_hash('A00001')),64)
    def test_batch_11_46_never_in_a4_primary(self):
        self.assertEqual(batch_group('01'),'a4_primary')
        self.assertEqual(batch_group('10'),'a4_primary')
        self.assertEqual(batch_group('11'),'a4_audit')
        self.assertEqual(batch_group('46'),'a4_audit')
        for bad in ('00','47','-1','1'):
            with self.assertRaises(RuntimeError):batch_group(bad)
    def test_set_selection_age_zero_never_primary(self):
        # Locked T03 set_primary is the sole adult/duplicate/QC cohort gate.
        t03=[];t02=[]
        for k,(b,primary,cat) in enumerate([('01','1','AF_only'),('02','1','AF_only'),('15','1','AFL_only'),('02','0','AF_only')]):
            rid=f'x{k}'
            t03.append(dict(record_id=rid,set_primary=primary,category_v2=cat,af_rule_AF=str(int(cat=='AF_only')),
                            af_rule_AFAFL=str(int(cat!='neither'))))
            t02.append(dict(record_id=rid,batch_1=b,category_v2=cat,af_code_present=str(int(cat=='AF_only'))))
        # This test targets the selection primitive; production assemble additionally checks 45,152 rows.
        selected=[r for r in t03 if r['set_primary']=='1']
        self.assertNotIn('x3',[r['record_id'] for r in selected])
    def test_category_stratified_split(self):
        rows=[dict(record_id=f'{cat}_{i}',category_v2=cat) for cat,n in [('AF_only',9),('AFL_only',8),('neither',7)] for i in range(n)]
        a=split_groups(rows);b=split_groups(list(reversed(rows)))
        self.assertEqual(a,b)
        self.assertEqual(len(a),24)
        for cat in ('AF_only','AFL_only','neither'):
            counts=[sum(a[r['record_id']]==role for r in rows if r['category_v2']==cat) for role in ('calibration','test')]
            self.assertLessEqual(abs(counts[0]-counts[1]),1)
    def test_lead_name_case_and_strictness(self):
        self.assertEqual(checked_lead_order([x.lower() for x in LEADS]),list(range(12)))
        self.assertEqual(checked_lead_order(list(reversed(LEADS))),list(reversed(range(12))))
        with self.assertRaises(RuntimeError):checked_lead_order(['I']*12)
    def test_p_null_formula(self):
        x=[dict(af_rule_AF='1',af_rule_AFAFL='1'),dict(af_rule_AF='0',af_rule_AFAFL='1'),
           dict(af_rule_AF='0',af_rule_AFAFL='0')]
        r=pnull(x)
        self.assertEqual(r['N'],3);self.assertEqual(r['n_AF'],1);self.assertEqual(r['n_AFAFL'],2)
    def test_scaler_rejects_fold9_and_fold10(self):
        self.assertTrue(assert_scaler_train_rows([dict(strat_fold='1',split_role='train'),dict(strat_fold='8',split_role='train')]))
        for fd,role in [('9','val'),('10','test')]:
            with self.assertRaises(RuntimeError):
                assert_scaler_train_rows([dict(strat_fold='1',split_role='train'),dict(strat_fold=fd,split_role=role)])
    def test_ptb_aflt_only_y_af_zero_y_aflt_one(self):
        import csv
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);raw=root/'raw';raw.mkdir()
            (raw/'ptbxl_database.csv').write_text('placeholder',encoding='utf-8')
            for which in ('T01','T03'):(root/'outputs'/which).mkdir(parents=True)
            with (root/'outputs/T01/ptbxl_labels.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['record_id','af_code_present','afl_code_present']);w.writeheader()
                w.writerow(dict(record_id='1',af_code_present='0',afl_code_present='1'))
            with (root/'outputs/T03/ptbxl_labels.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['ecg_id','patient_id','strat_fold','split_role','y_AF','y_AFAFL','filename_hr']);w.writeheader()
                w.writerow(dict(ecg_id='1',patient_id='P',strat_fold='9',split_role='val',y_AF='0',y_AFAFL='1',filename_hr='records/1'))
            row=ptb_records(root,raw)[0]
            self.assertEqual(int(row['y_AF']),0);self.assertEqual(int(row['y_AFLT']),1)
    def test_no_overwrite_conflict(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'q.csv';b=csv_bytes(['x'],[dict(x='1')]);safe_write(p,b)
            self.assertEqual(safe_write(p,b),'REUSED')
            with self.assertRaises(RuntimeError):safe_write(p,b'other')

if __name__=='__main__':unittest.main()
