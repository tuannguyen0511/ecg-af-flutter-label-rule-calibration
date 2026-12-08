import unittest,tempfile
from pathlib import Path
from unittest.mock import Mock
import numpy as np
from scipy.special import expit
from t12b_analysis import arrays,point,secondary,pooling,decompose,reversal,MODELS,COHORTS
from t12b_scope import Scope,freeze,open_once,refuse
from t12a_guard import sha,csv_blob

class Safety(unittest.TestCase):
    def data(self):
        rng=np.random.default_rng(451);x=[]
        for n in (600,700):
            a=rng.binomial(1,.18,n);l=np.maximum(a,rng.binomial(1,.09,n));s={m:rng.normal(size=n)+a*1.8+(l-a)*.65 for m in MODELS};x.append((a,l,s))
        return x
    def test_existing_output(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);out=p/'T12B';out.mkdir();(out/'scores_lsas_test_secondary.csv').touch()
            with self.assertRaises(RuntimeError):refuse(out,p/'report')
    def test_freeze_then_open_and_reopen(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);out=p/'T12B';f=freeze(out,p/'report',{'code':'a'*64},{c:{c+'1':{}} for c in COHORTS});self.assertEqual(f,sha(out/'FREEZE_RECEIPT.txt'));self.assertFalse((out/'TEST_OPENED.flag').exists());open_once(out,f);self.assertTrue((out/'TEST_OPENED.flag').exists())
            with self.assertRaises((RuntimeError,FileExistsError)):open_once(out,f)
    def test_modified_freeze(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);out=p/'T12B';f=freeze(out,p/'report',{}, {c:{} for c in COHORTS});(out/'FREEZE_RECEIPT.txt').write_text('bad')
            with self.assertRaises(RuntimeError):open_once(out,f)
            self.assertFalse((out/'TEST_OPENED.flag').exists())
    def test_changed_id_list(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);out=p/'T12B';f=freeze(out,p/'report',{}, {c:{c+'1':{}} for c in COHORTS});(out/'sph_test_ids.txt').write_text('wrong\n')
            with self.assertRaises(RuntimeError):open_once(out,f)
            self.assertFalse((out/'TEST_OPENED.flag').exists())
    def test_mimic_rejected(self):
        m=Mock();s=Scope(Path('/tmp/raw'),{}, {},Path('/tmp/none'),m)
        with self.assertRaises(RuntimeError):s.read('MIMIC',{'record_id':'1','split':'test'})
        self.assertFalse(m.mock_calls)
    def test_id_scope(self):
        m=Mock();s=Scope(Path('/tmp/raw'),{'SPH':{'A00001':{'record_id':'A00001','split':'test'}}},{'SPH':{'A00002'}},Path('/tmp/none'),m)
        for r in ({'record_id':'A00002','split':'test'},{'record_id':'A00001','split':'calibration'}):
            with self.assertRaises(RuntimeError):s.path('SPH',r)
        self.assertFalse(m.mock_calls)
    def test_score_join(self):
        meta={'1':dict(y_AF=0,y_ALL=0,category='neither')};scores={'1':dict(category_v2='neither',M3_AF_logit='0',M3_AF_probability='.5')};arrays(meta,scores,('M3',))
        with self.assertRaises(RuntimeError):arrays(meta,{'2':scores['1']},('M3',))
        scores['1']['M3_AF_probability']='.6'
        with self.assertRaises(RuntimeError):arrays(meta,scores,('M3',))
    def test_rank_reversal(self):
        self.assertTrue(reversal((.01,.02),(-.02,-.01)));self.assertTrue(reversal((-.02,-.01),(.01,.02)));self.assertFalse(reversal((0,.02),(-.02,-.01)));self.assertFalse(reversal((.01,.02),(.01,.03)))
    def test_decomposition(self):
        a,b=self.data();r=decompose('MIMIC',a,b);self.assertEqual(len(r),2);self.assertTrue(all(v['status']=='EXPLORATORY' and v['identity_abs_error']<1e-12 for v in r))
    def test_a5_equivalence(self):
        import t05_statistics as st
        from t11c_fit import fit
        a,b=self.data();audit=dict(lbfgs_fits=0,irls_fits=0,failed_fits=0);p,_=point(a,b,audit)
        def frame(x):
            af,al,s=x;ss={'M1':s['M4'],'M2':s['M5'],'M3':s['M3']};return st.Frame(np.arange(len(af)),{'AF':af,'ALL':al},ss,{k:expit(v) for k,v in ss.items()},np.where(af,'AF_only',np.where(al,'AFL_only','neither')),np.array(['Unknown']*len(af)))
        old=st.fit_linear;st.fit_linear=lambda y,s:fit(s,y)
        try:q,_=st.evaluate(frame(a),frame(b),{},full_cell_diagnostics=False,sex=False)
        finally:st.fit_linear=old
        for m,alias in [('M3','M3'),('M4','M1'),('M5','M2')]:
            for k in ('P_model','P_null','E','E_over_P_null'):self.assertAlmostEqual(p[m+'.'+k],q[alias+'.'+k],places=13)
            for c in ('C1','C2','C3'):self.assertAlmostEqual(p[m+'.'+c],q[alias+'.'+c+'.brier'],places=13)
    def test_paired_bootstrap_determinism(self):
        a,b=self.data();r=secondary('LSAS',a,b,20);z=secondary('LSAS',a,b,20);self.assertEqual(r,z);self.assertEqual(len(r[0]),12);self.assertEqual(len(r[1]),9);self.assertEqual(len(r[3]),80);self.assertEqual(r[4]['bootstrap_invalid'],0);self.assertEqual(csv_blob(r[0]),csv_blob(z[0]));self.assertTrue(all(v['variance']>0 for v in r[2]))
    def test_pool_excludes_mimic(self):
        a,b=self.data();pr=secondary('LSAS',a,b,20)[2];rows=[dict(r,cohort=c,E=r['E']+i*.001) for i,c in enumerate(COHORTS) for r in pr];p=pooling(rows);q=pooling(rows+[dict(r,cohort='MIMIC',E=100) for r in pr]);self.assertEqual(p,q);self.assertEqual(len(p),3);self.assertTrue(all(r['k']==3 for r in p))
if __name__=='__main__':unittest.main()
