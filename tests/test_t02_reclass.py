"""T02 deterministic unit and synthetic integration tests, offline only."""
import csv
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import t02_lsas_reclass as t


class TestT02Reclass(unittest.TestCase):
    def test_unknown_plus_af_stays_af_only(self):
        cat,af,afl=t.category_v2(['999999999',t.AF],'DX_OK','OK','12','')
        self.assertEqual((cat,af,afl),('AF_only',True,False))
        with self.subTest('AF and AFL'):
            self.assertEqual(t.category_v2([t.AF,t.AFL],'DX_OK','OK','12','')[0],'AF_and_AFL')
        with self.subTest('neither unknown'):
            self.assertEqual(t.category_v2(['0'],'DX_OK','OK','12','')[0],'neither')

    def test_empty_dx_unreadable(self):
        for fields in [{},{'dx':['']},{'dx':['Unknown']}]:
            dx,status,invalid=t.parse_header_dx(fields)
            self.assertEqual(t.category_v2(dx,status,'OK','12','')[0],'unreadable')
        self.assertEqual(t.parse_header_dx({'dx':['0,999999']}),( ['0','999999'],'DX_OK', []))
        self.assertEqual(t.parse_header_dx({'dx':['foo,164889003']})[1],'DX_UNPARSEABLE')

    def test_age_zero_separate(self):
        self.assertEqual(t.age_bucket('0'),'age_zero')
        self.assertEqual(t.age_bucket('0.0'),'age_zero')
        self.assertEqual(t.age_bucket('17'),'age_below_18')
        self.assertEqual(t.age_bucket('18'),'age_ge_18')
        self.assertEqual(t.age_bucket(''),'missing_age')
        with self.assertRaisesRegex(RuntimeError,'AGE_NOT_IN_DECLARED_BUCKETS'):
            t.age_bucket('0.5')

    def test_signal_gate(self):
        self.assertEqual(t.category_v2([t.AF],'DX_OK','ERROR','12','')[0],'unreadable')
        self.assertEqual(t.category_v2([t.AF],'DX_OK','OK','11','')[0],'unreadable')
        self.assertEqual(t.category_v2([t.AF],'DX_OK','OK','12','WAVEFORM_ERROR')[0],'unreadable')

    def test_record_id_batch_and_blocks(self):
        self.assertEqual(t.source_batches('outer/WFDBRecords/01/010/JS00012'),('01','010'))
        self.assertEqual(t.record_numeric_block('outer/WFDBRecords/01/010/JS00123')[0], '000000000-000000999')
        self.assertEqual(t.record_numeric_block('A00999')[0], '000000000-000000999')
        self.assertEqual(t.record_numeric_block('A01000')[0], '000001000-000001999')
        self.assertEqual(t.record_numeric_block('JS_ABC')[0], 'ID_NOT_NUMERIC')

    def test_brier_arithmetic(self):
        rows=[{'category_v2':'AFL_only'}]*2+[{'category_v2':'neither'}]*2
        vals=t.brier_rows(rows)
        self.assertEqual((len(vals),vals[0]['delta_brier'],vals[-1]['delta_brier']),
                         (5,'0.450000000000','0.000000000000'))

    def test_duplicate_mismatch(self):
        r1=dict(record_id='a',dx_codes=t.AF,category_v2='AF_only',category_t01='unreadable',
                age='20',sex='M',af_code_present=1,afl_code_present=0)
        r2=dict(record_id='b',dx_codes=t.AFL,category_v2='AFL_only',category_t01='AFL_only',
                age='0',sex='F',af_code_present=0,afl_code_present=1)
        rows,summary=t.duplicate_pairs([{'dataset':'lsas','variant':'raw','record_id':'a','group_sha256':'z'},
                                        {'dataset':'lsas','variant':'raw','record_id':'b','group_sha256':'z'}],
                                        {'a':r1,'b':r2})
        self.assertEqual((len(rows),rows[0]['af_afl_status_differs'],summary[0]['pair_count']),(1,1,1))

    def test_csv_digest_and_immutable_existing(self):
        blob=t.csv_blob(['id','value'],[{'id':'a','value':'x'},{'id':'b','value':'y'}])
        self.assertEqual(blob,t.csv_blob(['id','value'],[{'id':'a','value':'x'},{'id':'b','value':'y'}]))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'f.csv'
            self.assertEqual(t.atomic_identical(p,blob),'CREATED')
            self.assertEqual(t.atomic_identical(p,blob),'REUSED')
            with self.assertRaisesRegex(RuntimeError,'OUTPUT_CONFLICT'):
                t.atomic_identical(p,b'other')

    def test_manifest_tamper_detected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/'test.csv').write_bytes(b'x')
            (p/'MANIFEST.sha256').write_text(t.sha_bytes(b'x')+'  test.csv\n')
            self.assertEqual(t.verify_manifest(p)[1],1)
            (p/'test.csv').write_bytes(b'y')
            with self.assertRaisesRegex(RuntimeError,'INPUT_SHA256_FAIL'):
                t.verify_manifest(p)

    def test_memory_peak_numeric(self):
        n=t.memory_peak_mb()
        self.assertGreater(n,0)


class TestSyntheticT02Pipeline(unittest.TestCase):
    def make_project(self,d):
        research=Path(d)
        project=research/t.PROJECT
        root=research/'Shared_Data/raw/LSAS-ECG_ecg-arrhythmia_v1.0.0'
        source=root/'lsas'
        batch=source/'WFDBRecords/01/010'
        batch.mkdir(parents=True)
        (project/'plan').mkdir(parents=True)
        (project/'configs').mkdir()
        (project/'outputs/T01').mkdir(parents=True)
        (project/'plan/03_Ke_hoach_ECG_12_chuyen_dao.md').write_text('# T02 synthetic test')
        (project/'PROJECT_STATE.md').write_text('PROJECT_ID=NCHU_5090_A03\nTASK_ID=T02\n')
        (project/'configs/t01_paths.yaml').write_text(
            'project_dir: NCHU_5090_A03\nlsas_raw: Shared_Data/raw/LSAS-ECG_ecg-arrhythmia_v1.0.0\n')
        (source/'ConditionNames_SNOMED-CT.csv').write_text(
            'Acronym,Full Name,SNOMED-CT\nAF,Atrial fibrillation,164889003\nAFL,Atrial flutter,164890007\nNORM,Normal sinus rhythm,426783006\n',encoding='utf-8')
        labels=[];signals=[];dups=[]
        data=[('JS00001','164889003,999999','25','M','unreadable','OK','12',''),
              ('JS00002','','0','F','unreadable','OK','12',''),
              ('JS00003','164890007','20','M','AFL_only','OK','12',''),
              ('JS00004','164889003,164890007,426783006','30','F','AF_and_AFL','OK','12',''),
              ('JS00005','164889003','17','M','unreadable','ERROR','11','BAD')]
        for name,dx,age,sex,old,status,leads,error in data:
            relative='lsas/WFDBRecords/01/010/'+name
            (batch/(name+'.hea')).write_text(name+' 12 500 5000\n#Age: '+age+'\n#Sex: '+sex+'\n#Dx: '+dx+'\n')
            labels.append(dict(record_id=relative,source_header=relative+'.hea',category=old,age=age,sex=sex,
                               all_rhythm_codes='|'.join(sorted(set(dx.split(',')) - {''}))))
            signals.append(dict(record_id=relative,variant='raw',status=status,n_leads=leads,error=error))
            if name in ('JS00001','JS00004'):
                dups.append(dict(dataset='lsas',record_id=relative,variant='raw',group_sha256='a'*64))
        td=project/'outputs/T01'
        files={
            'lsas_labels.csv':t.csv_blob(['record_id','source_header','category','age','sex','all_rhythm_codes'],labels),
            'signals_lsas.csv':t.csv_blob(['record_id','variant','status','n_leads','error'],signals),
            'duplicate_groups.csv':t.csv_blob(['dataset','record_id','variant','group_sha256'],dups),
            'label_dictionary.csv':t.csv_blob(['dataset','code','source_file'],
                                  [{'dataset':'lsas','code':t.AF,'source_file':'lsas/ConditionNames_SNOMED-CT.csv'}]),
        }
        for name,b in files.items():
            (td/name).write_bytes(b)
        (td/'MANIFEST.sha256').write_text(''.join(t.sha_bytes(files[name])+'  '+name+'\n' for name in sorted(files)))
        return project,td

    def test_end_to_end_twice_and_reject_t01_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            p,td=self.make_project(d)
            original=t.sha_file(td/'MANIFEST.sha256')
            with mock.patch.object(t,'EXPECTED_T01_MANIFEST',original), \
                 mock.patch.object(t,'EXPECTED_N',5), \
                 mock.patch.object(t,'EXPECTED_AF',3), \
                 mock.patch.object(t,'EXPECTED_AFL',2):
                self.assertEqual(t.audit(p),0)
                out=p/'outputs/T02'
                before={x.name:t.sha_file(x) for x in out.glob('*.csv')}
                self.assertEqual(t.audit(p,fresh=True),0)
                self.assertEqual(t.audit(p),0)  # First-run report is preserved, not overwritten.
                after={x.name:t.sha_file(x) for x in out.glob('*.csv')}
                self.assertEqual(before,after)
                counts=t.load_csv(out/'counts_lsas_v2_vs_t01.csv')
                all_counts=next(x for x in counts if x['age_subset']=='all')
                self.assertEqual((all_counts['N'],all_counts['v2_unreadable'],all_counts['v2_AF_only']),('5','2','1'))
                recs=t.load_csv(out/'lsas_labels_v2.csv')
                self.assertEqual(sum(r['age_status']=='age_zero' for r in recs),1)
                self.assertEqual(len(t.load_csv(out/'duplicate_pairs_lsas.csv')),1)
                self.assertEqual(t.load_csv(out/'duplicate_pairs_lsas.csv')[0]['af_afl_status_differs'],'1')
                # Changing a T01 CSV is a hard failure; it is never silently trusted.
                with (td/'lsas_labels.csv').open('ab') as f:f.write(b'bad')
                with self.assertRaisesRegex(RuntimeError,'INPUT_SHA256_FAIL'):
                    t.audit(p,fresh=True)


if __name__=='__main__':
    unittest.main(verbosity=2)
