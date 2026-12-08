import sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import t10a_sim as s
import numpy as np
import warnings
from unittest.mock import patch
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
class Tests(unittest.TestCase):
    def test_identity_and_counts(self):
        r=np.random.default_rng(20261129);c=s.draw(r,3,.5,.04,.003,1000);t=s.draw(r,3,.5,.04,.003,1000)
        self.assertEqual(np.bincount(c[1]).tolist(),[957,40,3]);e,_,_,i,m=s.endpoint(c,t);self.assertLess(abs(e-i-m),1e-12)
    def test_pure_prevalence(self):
        r=np.random.default_rng(20261129);v=np.array([s.endpoint(s.draw(r,0,.5,.18,.045,1000),s.draw(r,0,.5,.18,.045,1000))[0] for _ in range(200)])
        se=v.std(ddof=1)/np.sqrt(len(v));print(f'PURE_PREVALENCE_MEAN={v.mean():.12g} SE={se:.12g}');self.assertLess(abs(v.mean()),3*se)
    def test_stratification(self):
        r=np.random.default_rng(1);_,y=s.draw(r,3,.5,.04,.003,1000);f=s.folds(y,r);self.assertEqual(sorted(np.concatenate(f).tolist()),list(range(1000)));self.assertLessEqual(max(sum(y[i]!=0) for i in f)-min(sum(y[i]!=0) for i in f),1)
    def test_reparameterization(self):
        x=np.repeat([-2.,2.],100);y=np.r_[np.repeat([0,1],[75,25]),np.repeat([0,1],[25,75])]
        with warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning);warnings.simplefilter('ignore',FutureWarning)
            direct=LogisticRegression(penalty=None,solver='lbfgs',max_iter=1000,tol=1e-10).fit(x[:,None],y)
        a,b=s.fit(x,y);dc=max(abs(a-direct.intercept_[0]),abs(b-direct.coef_[0,0]));dp=np.max(abs(s.expit(a+b*x)-direct.predict_proba(x[:,None])[:,1]))
        print(f'N1_EQUIVALENCE_COEF_MAX={dc:.12g} PRED_MAX={dp:.12g}');self.assertLessEqual(dc,1e-8);self.assertLessEqual(dp,1e-10)
        # Check the nonzero training mean back-transform against the analytical MLE.
        a,b=s.fit(x+3,y);self.assertLess(abs(a+3*b),1e-8);self.assertLess(abs(b-np.log(3)/2),1e-8)
    def test_irls_and_failure(self):
        class BadFit:
            def __init__(self,**kw):pass
            def fit(self,x,y):
                self.intercept_=np.array([0.]);self.coef_=np.array([[0.]]);warnings.warn('forced status=2',ConvergenceWarning);return self
        x=np.repeat([-2.,2.],100);y=np.r_[np.repeat([0,1],[75,25]),np.repeat([0,1],[25,75])]
        audit=dict(lbfgs_fits=0,irls_fits=0,failed_fits=0)
        with patch.object(s,'LogisticRegression',BadFit):a,b=s.fit(x,y,audit)
        self.assertEqual(audit['irls_fits'],1);self.assertLess(abs(b-np.log(3)/2),1e-8)
        with self.assertRaises(s.FitFailed):s.fit(x,np.zeros(len(x)),audit)
        self.assertEqual(audit['failed_fits'],1)
    def test_rng_preserved_on_failed_replicate(self):
        cell=(3,.25,.04,.003,1000);r=np.random.default_rng(20261129);q=np.random.default_rng(20261129)
        s.replicate(r,cell)
        with patch.object(s,'fit',side_effect=s.FitFailed('FORCED')):v=s.replicate(q,cell)
        self.assertEqual(v[8],'FIT_FAILED');self.assertEqual(r.bit_generator.state,q.bit_generator.state)
    def test_determinism(self):
        with tempfile.TemporaryDirectory() as t:
            a=Path(t)/'a';b=Path(t)/'b';g=((3,5),(.25,),(.04,),(.003,),(5000,));s.simulate(a,g,2);s.simulate(b,g,2);s.compare(a,b)
if __name__=='__main__':unittest.main(verbosity=2)
