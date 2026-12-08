import unittest,sys,tempfile,types
from pathlib import Path
from unittest.mock import Mock,patch
import numpy as np
from sklearn.metrics import roc_auc_score
from t13_features import *
from t13_io import Scope,GateError,PhysicalAdapter,sha
from t13_stats import fit,predict,oof,auc_ci,youden,proportions
from t13_run import stage2,stage2_gate,blob,cblob,DEV_COLS,one

def synthetic():
    t=np.arange(N)/FS;q=np.arange(280,4800,435);s=np.zeros(N)
    for i in q:s+=1.3*np.exp(-((np.arange(N)-i)/5)**2)-.25*np.exp(-((np.arange(N)-i-12)/6)**2)+.2*np.exp(-((np.arange(N)-i-105)/24)**2)
    a=np.zeros((N,12));a[:,1]=s+.15*np.sin(2*np.pi*5*t);a[:,6]=.8*s+.15*np.sin(2*np.pi*7*t);a[:,10]=s
    return a,q

class Tests(unittest.TestCase):
    def test_known_spectra(self):
        a,q=synthetic();f,j,n=extract(a,np.zeros(12),lambda x:q)
        self.assertEqual(j,1);self.assertEqual(n,len(q));self.assertLess(abs(f[2]-5),.2);self.assertLess(abs(f[4]-7),.2);self.assertTrue(0<=f[3]<=1 and 0<=f[5]<=1)
        print('T13_SYNTHETIC_DOM',f[2],f[4],flush=True)
    def test_actual_xqrs_if_installed(self):
        try:from wfdb.processing import xqrs_detect
        except ImportError:self.skipTest('WFDB absent in local development environment; PC must supply it')
        a,_=synthetic();f,j,n=extract(a,np.zeros(12),lambda x:xqrs_detect(sig=x,fs=500,verbose=False))
        self.assertGreaterEqual(n,4);self.assertLess(abs(f[2]-5),.2);self.assertLess(abs(f[4]-7),.2)
        print('T13_SYNTHETIC_REAL_XQRS_PASS',n,f[2],f[4],flush=True)
    def test_rr(self):
        a=np.arange(0,3000,400);b=np.array([0,300,900,1200,1800,2100,2700]);x=rr_features_from_beats(a);y=rr_features_from_beats(b);self.assertTrue(all(j>i for i,j in zip(x,y)))
    def test_missing_threshold_and_fallback(self):
        a,q=synthetic();a[:250,1]=np.nan;a[:3,6]=np.inf;x,c=filled(a);self.assertEqual(c[1],250);self.assertTrue(np.isfinite(x[:,1]).all());a[250,1]=np.nan
        with self.assertRaises(FeatureFail):filled(a)
        a,q=synthetic();a[:251,10]=np.nan;x,c=filled(a)
        self.assertEqual(detect(x,c,lambda z:q)[1],1)
        with self.assertRaisesRegex(FeatureFail,'V5'):detect(x,c,lambda z:[])
        a,q=synthetic();x,c=filled(a);d=iter([np.array([1,2]),q]);self.assertEqual(detect(x,c,lambda z:next(d))[1],10)
    def test_forbidden_guard_before_io(self):
        with tempfile.TemporaryDirectory() as t:
            s=Scope(Path(t),{'a':{'rel':'allowed'}},{'test'},'.dat');adapter=Mock()
            with self.assertRaises(GateError):s.load('test',adapter)
            with self.assertRaises(GateError):s.load('unknown',adapter)
            adapter.load.assert_not_called();self.assertEqual(s.reads,0);self.assertEqual(s.denied,2)
    def test_gate_failure_never_stage2(self):
        # Passing deliberately unusable inputs proves no LSAS metadata/header access.
        poison=Mock(side_effect=AssertionError('stage2 accessed'))
        with patch('t13_run.lsas_scope',poison),patch('t13_run.group_function',poison):
            self.assertIsNone(stage2(None,None,None,None,None,.7999,None,None,None,[]))
        poison.assert_not_called()
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'rule_lock.json';self.assertFalse(stage2_gate(.79,p,'x'))
            with self.assertRaises(GateError):stage2_gate(.8,p,'x')
            p.write_bytes(b'lock');self.assertTrue(stage2_gate(.8,p,sha(p)))
    def test_feature_repeat(self):
        a,q=synthetic();r=[];s=[]
        for i in range(20):
            x=a.copy();x[:,1]+=i*1e-4*np.sin(np.arange(N)/FS*2*np.pi*5);f=extract(x,np.zeros(12),lambda z:q)[0];r.append(dict(zip(['f'+str(j) for j in range(1,7)],f)))
            f=extract(x,np.zeros(12),lambda z:q)[0];s.append(dict(zip(['f'+str(j) for j in range(1,7)],f)))
        self.assertEqual(cblob(r,DEV_COLS),cblob(s,DEV_COLS))
    def test_auc_weighted_bootstrap(self):
        y=np.array([0,0,1,1,0,1]);p=np.array([.1,.5,.5,.8,.2,.9]);c=np.array([1,1,2,3,4,4]);a=auc_ci(y,p,c,b=100,seed=22)
        self.assertAlmostEqual(a['auc'],roc_auc_score(y,p));self.assertEqual(a,auc_ci(y,p,c,b=100,seed=22));self.assertEqual(a['bootstrap_valid']+a['bootstrap_invalid'],100)
        ids,inv=np.unique(c,return_inverse=True);rng=np.random.default_rng(22);v=[]
        for _ in range(100):
            ix=np.concatenate([np.flatnonzero(inv==j) for j in rng.integers(0,len(ids),len(ids))]);
            if len(set(y[ix]))==2:v.append(roc_auc_score(y[ix],p[ix]))
        np.testing.assert_allclose(a['ci95'],np.percentile(v,[2.5,97.5]))
    def test_youden_tie(self):
        y=np.array([1,0,1,0]);p=np.array([.9,.8,.7,.6]);self.assertEqual(youden(y,p),.7)
    def test_oof_and_rule(self):
        rng=np.random.default_rng(7);y=np.tile([0,0,0,1,1,0,1,0,0,1],9);fold=np.repeat(np.arange(1,10),10);x=rng.normal(size=(90,6))+y[:,None]*.5;p,r=oof(x,y,fold)
        for f,z in enumerate(r,1):np.testing.assert_allclose(z['mean'],x[fold!=f].mean(axis=0));np.testing.assert_allclose(p[fold==f],predict(z,x[fold==f]))
        self.assertEqual(len(p),90);self.assertTrue(np.isfinite(p).all());a=proportions(p,.5,b=30);self.assertEqual(a['n_af_like']+a['n_afl_like'],90)
    def test_adapter_mock(self):
        a,q=synthetic();a[1,1]=np.nan;names=list(LEADS);rev=list(reversed(range(12)));r=types.SimpleNamespace(p_signal=a[:,rev]*1000,sig_name=[names[i] for i in rev],units=['uV']*12)
        wf=types.SimpleNamespace();wf.rdrecord=lambda p,**kw:r;wf.rdheader=lambda p:types.SimpleNamespace(fs=500,sig_len=5000,n_sig=12,file_name=['rec.dat']*12)
        def loader(p):
            z=wf.rdrecord(str(p),physical=True);idx=[z.sig_name.index(n) for n in LEADS];return z.p_signal[:,idx]/1000
        def rr_features(x):return 'xqrs'
        mod=types.SimpleNamespace(load_physical=loader,rr_features=rr_features)
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'rec';p.with_suffix('.hea').touch();p.with_suffix('.dat').touch();ad=PhysicalAdapter(mod,wf);out,c=ad.load(p,'.dat');expected,counts=filled(a);np.testing.assert_allclose(out,expected);np.testing.assert_array_equal(c,counts);self.assertIs(wf.rdrecord('test'),r)

if __name__=='__main__':unittest.main(verbosity=2)
