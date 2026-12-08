import sys,unittest,tempfile,hashlib,csv,io
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from t05_statistics import (Frame,fit_linear,fit_offset,brier,pnull_formula,evaluate,
                             InvalidResample,ci)
from t05_analyze import estimates_and_bootstrap
from t05_plot import calibration_bins,plot_png
from scipy.special import expit

THRESH={'M1':0.0,'M2':0.0,'M3':0.0}

def make_data(n=150,seed=123):
    rng=np.random.default_rng(seed)
    z=rng.standard_normal(n)
    ya=(rng.random(n)<expit(-1.3+0.65*z)).astype(np.int8)
    yf=np.minimum(ya,(rng.random(n)<.65).astype(np.int8))
    if not (0<yf.sum()<n and 0<ya.sum()<n):raise ValueError('bad synthetic seed')
    return Frame(np.asarray([str(i) for i in range(n)]),
         {'AF':yf,'ALL':ya},
         {'M1':z-.1,'M2':z+.2,'M3':z*.8+.1},
         {'M1':expit(z-.1),'M2':expit(z+.2),'M3':expit(.8*z+.1)},
         np.asarray(['AFL_only' if a and not f else 'AF_only' if f else 'neither' for f,a in zip(yf,ya)]),
         np.asarray(['Male' if i%2==0 else 'Female' for i in range(n)]))

class T05Stats(unittest.TestCase):
    def test_brier_known(self):
        self.assertAlmostEqual(brier(np.array([0.2,.9]),np.array([0,1])),.025,places=12)
    def test_brier_invalid_length(self):
        with self.assertRaises(RuntimeError):brier(np.array([.1]),np.array([1,0]))
    def test_recalibration_fit(self):
        rng=np.random.default_rng(3);x=rng.normal(size=500)
        y=(rng.uniform(size=500)<expit(-.4+1.2*x)).astype(int)
        a,b=fit_linear(y,x)
        self.assertTrue(np.isfinite([a,b]).all());self.assertGreater(b,.4)
    def test_intercept_only_gradient(self):
        rng=np.random.default_rng(4);x=rng.normal(size=300);y=np.array([0,1]*150)
        a=fit_offset(y,x)
        self.assertAlmostEqual(float(np.mean(expit(a+x))),float(np.mean(y)),places=10)
    def test_missing_class_invalid(self):
        with self.assertRaises(InvalidResample):fit_linear(np.zeros(20,dtype=int),np.arange(20.))
    def test_p_null_closed_form_1e9(self):
        rng=np.random.default_rng(11)
        for af,all_ in [(0.1,.25),(.2,.35),(.12,.12),(.01,.3)]:
            n=10000;qaf=af;qall=all_
            y=np.r_[np.ones(int(n*all_)),np.zeros(n-int(n*all_))]
            obs=brier(np.full(n,qaf),y)-brier(np.full(n,qall),y)
            self.assertLess(abs(obs-pnull_formula(af,all_)),1e-9)
    def test_E_formula(self):
        c=make_data(150,4);t=make_data(145,9)
        metrics,_=evaluate(c,t,THRESH,full_cell_diagnostics=False)
        self.assertAlmostEqual(metrics['M3.E'],metrics['M3.P_model']-metrics['M3.P_null'],places=12)
        self.assertAlmostEqual(metrics['M3.P_model'],metrics['M3.C2.brier']-metrics['M3.C3.brier'],places=12)
    def test_bootstrap_reproducible_same_seed(self):
        c=make_data(130,5);t=make_data(140,7)
        a=estimates_and_bootstrap(c,t,THRESH,replicates=3,seed=20261120,full=False)
        b=estimates_and_bootstrap(c,t,THRESH,replicates=3,seed=20261120,full=False)
        self.assertEqual(a[3],b[3]);self.assertEqual(a[4],b[4]);self.assertEqual(a[0],b[0])
    def test_percentile_linear(self):
        low,hi=ci([1.,2.,3.,4.])
        self.assertEqual(low,'1.075');self.assertEqual(hi,'3.925')
    def test_cells_correct_order(self):
        c=make_data(150,4);t=make_data(145,9)
        q,p=evaluate(c,t,THRESH,full_cell_diagnostics=False)
        self.assertAlmostEqual(q['M3.C1.brier'],brier(p['M3']['AF'],t.y['AF']))
        self.assertAlmostEqual(q['M3.C4.brier'],brier(p['M3']['ALL'],t.y['AF']))
    def test_no_m3_aflt_use_in_stats(self):
        c=make_data(150,4);t=make_data(145,9)
        a,_=evaluate(c,t,THRESH,full_cell_diagnostics=False)
        self.assertFalse(any('AFLT_logit' in x for x in a))
    def test_calibration_bins_deterministic(self):
        q=np.linspace(0,1,101);y=(q>.5).astype(int)
        a=calibration_bins(q,y);b=calibration_bins(q,y)
        self.assertEqual(a,b);self.assertEqual(len(a),10)
        self.assertEqual(sum(r['n'] for r in a),101)
    def test_png_deterministic(self):
        q=np.linspace(0,1,101);y=(q>.5).astype(int)
        bins=calibration_bins(q,y)
        a=plot_png(bins,'C1');b=plot_png(bins,'C1')
        self.assertTrue(a.startswith(b'\x89PNG\r\n\x1a\n'))
        self.assertEqual(hashlib.sha256(a).digest(),hashlib.sha256(b).digest())

if __name__=='__main__':unittest.main()
