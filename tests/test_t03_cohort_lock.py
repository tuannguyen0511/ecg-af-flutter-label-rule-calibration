"""Synthetic tests of frozen T03 split and cohort arithmetic. No datasets required."""
import importlib.util
import pathlib
import tempfile
import unittest
from unittest.mock import patch
import json
import sys

SOURCE=pathlib.Path(__file__).resolve().parents[1]/'src/t03_cohort_lock.py'
spec=importlib.util.spec_from_file_location('t03_cohort_lock',SOURCE)
t03=importlib.util.module_from_spec(spec)
spec.loader.exec_module(t03)


def rec(rid,cat='neither',age='age_ge_18',af=0,afl=0):
    return dict(record_id=rid,category_v2=cat,age_status=age,
                age='40',sex='Male',af_code_present=str(af),afl_code_present=str(afl))

class Tests(unittest.TestCase):
    def test_split_hash_deterministic(self):
        k=t03.split_key('abc')
        self.assertEqual(k,t03.split_key('abc'))
        import hashlib
        self.assertEqual(k,hashlib.sha256(b'A03-G1-split-v1abc').hexdigest())
        self.assertEqual(len(k),64)

    def test_duplicate_record_never_in_primary(self):
        a=rec('1'); self.assertFalse(t03.cohort_select(a,{'1'},True))
        self.assertFalse(t03.cohort_select(a,{'1'},False))

    def test_age_zero_never_primary(self):
        a=rec('1',age='age_zero')
        self.assertFalse(t03.cohort_select(a,set(),True))
        self.assertTrue(t03.cohort_select(a,set(),False))

    def test_unreadable_never_selected(self):
        a=rec('1','unreadable')
        self.assertFalse(t03.cohort_select(a,set(),False))

    def test_ptb_afl_only_binary_labels(self):
        with tempfile.TemporaryDirectory() as td:
            root=pathlib.Path(td)
            (root/'records100').mkdir()
            (root/'ptbxl_database.csv').write_text('ecg_id,patient_id,strat_fold,scp_codes,filename_hr\n1,101,1,"{\'AFLT\': 0}",records100/00001_hr\n',encoding='utf-8')
            (root/'scp_statements.csv').write_text(',description\nAFIB,AF\nAFLT,AFL\n',encoding='utf-8')
            labs,folds,over=t03.ptb_labels_and_folds(root)
            self.assertEqual((labs[0]['y_AF'],labs[0]['y_AFAFL']),(0,1))
            self.assertEqual(folds[0]['AFLT_only'],1)

    def test_half_stratified_no_overlaps(self):
        rows=[rec(str(i),'AF_only',af=1) for i in range(5)]+[rec('n'+str(i),'neither') for i in range(4)]
        pp=t03.make_splits(rows,'primary')
        self.assertEqual((sum(pp[x['record_id']]=='calibration' for x in rows if x['category_v2']=='AF_only'),
                          sum(pp[x['record_id']]=='test' for x in rows if x['category_v2']=='AF_only')),(2,3))
        self.assertEqual(set(pp),{r['record_id'] for r in rows})

    def test_split_manifest_membership(self):
        rows=[rec('1','AF_only',af=1),rec('2','AFL_only',afl=1),
              rec('3','neither',age='age_zero'),rec('4','unreadable'),rec('5')]
        p,aa,out,counts,pp=t03.split_manifests(rows,{'5'})
        self.assertEqual({r['record_id'] for r in p},{'1','2'})
        self.assertEqual({r['record_id'] for r in aa},{'1','2','3'})
        self.assertEqual(len(out),5)
        self.assertEqual(sum(r['N'] for r in counts if r['analysis_set']=='primary'),len(p))

    def test_duplicate_union(self):
        self.assertEqual(t03.duplicate_set([dict(record_id_1='a',record_id_2='b')]),{'a','b'})
        with self.assertRaises(RuntimeError):t03.duplicate_set([dict(record_id_1='a',record_id_2='a')])

    def test_pnull_is_difference_square(self):
        rows=[rec('a','AF_only',af=1),rec('b','AFL_only',afl=1),rec('c')]
        value=t03.pnull(rows)
        self.assertAlmostEqual(float(value[t03.FORMULA]),(1/3)**2,places=11)

    def test_csv_determinism_and_no_overwrite(self):
        cols=['id','x'];rows=[dict(id=1,x='a'),dict(id=2,x='b')]
        b1=t03.csv_blob(cols,rows);b2=t03.csv_blob(cols,rows)
        self.assertEqual(t03.sha_bytes(b1),t03.sha_bytes(b2))
        with tempfile.TemporaryDirectory() as td:
            p=pathlib.Path(td)/'file.csv'
            self.assertEqual(t03.save_identical(p,b1,False),'CREATED')
            self.assertEqual(t03.save_identical(p,b1,True),'REUSED')
            with self.assertRaises(RuntimeError):t03.save_identical(p,b'x',False)

    def test_manifest_rejects_mutation(self):
        with tempfile.TemporaryDirectory() as td:
            d=pathlib.Path(td)
            p=d/'a.csv';p.write_bytes(b'one')
            m=d/'MANIFEST.sha256';m.write_text(t03.digest(p)+'  a.csv\n')
            t03.verify_manifest(d,t03.digest(m),('a.csv',))
            p.write_bytes(b'two')
            with self.assertRaises(RuntimeError):t03.verify_manifest(d,t03.digest(m))

    def test_qc_summary_int_types(self):
        r=dict(dataset='lsas',label_group='neither',qc_status='OK',fs='500',n_samples=1000,n_leads=12,
              lead_order_matches_ptb=0,any_nan=1,n_flat_leads=1,n_clipping_leads=1)
        result=t03.qc_summary([r])[0]
        self.assertEqual((result['lead_order_mismatch'],result['any_nan_records'],
                          result['flat_lead_records'],result['clipping_records']),(1,1,1,1))

if __name__=='__main__':unittest.main()

class SignalTests(unittest.TestCase):
    def test_physical_qc_flat_and_clipping(self):
        import numpy as np
        import types
        data=np.arange(20*12,dtype=float).reshape(20,12)
        data[:,0]=3.0  # constant lead
        rec=types.SimpleNamespace(p_signal=data,fs=500,sig_name=list(t03.LEADS),units=['mV']*12)
        fake=types.SimpleNamespace(rdrecord=lambda *a,**kw:rec)
        with patch.dict(sys.modules,{'wfdb':fake}):
            v=t03.scan_qc(pathlib.Path('not-read'), 'one','lsas','neither')
        self.assertEqual(v['qc_status'],'OK')
        self.assertEqual(v['lead_order_matches_ptb'],1)
        self.assertEqual(v['n_flat_leads'],1)
        self.assertTrue(v['n_clipping_leads']>=1)
        self.assertEqual(v['any_nan'],0)

    def test_qc_checkpoint_resume_and_fresh_match(self):
        import types
        import numpy as np
        with tempfile.TemporaryDirectory() as td:
            path=pathlib.Path(td)/'qc.sqlite'
            meta={'task_id':'T03','t01':'a','t02':'b','script_sha256':'c'}
            rec=types.SimpleNamespace(p_signal=np.arange(240,dtype=float).reshape(20,12),fs=500,
                                      sig_name=list(t03.LEADS),units=['mV']*12)
            fake=types.SimpleNamespace(rdrecord=lambda *a,**kw:rec)
            with patch.dict(sys.modules,{'wfdb':fake}):
                conn=t03.checkpoint_open(path,meta)
                a,new,reused=t03.qc_collection([('lsas','id1','neither',pathlib.Path('fake'))],conn)
                self.assertEqual((new,reused),(1,0));conn.close()
                conn=t03.checkpoint_open(path,meta,readonly=True)
                b,new,reused=t03.qc_collection([('lsas','id1','neither',pathlib.Path('fake'))],conn,fresh=True)
                self.assertEqual(a,b);conn.close()
                conn=t03.checkpoint_open(path,meta)
                with self.assertRaises(RuntimeError):
                    t03.checkpoint_open(path,{'task_id':'T03','bad':'other'})
                conn.close()
