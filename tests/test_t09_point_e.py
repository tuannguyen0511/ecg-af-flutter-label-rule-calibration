"""Independent Director-style point E recomputation on synthetic records.

On target PC this test imports existing *frozen* T05, not a bundled duplicate.
Local source-free runs transparently report SKIP instead of claiming integration PASS.
"""
import importlib.util,os,sys,unittest
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

class TestIndependentE(unittest.TestCase):
    def test_t05_point_E_direct_algebra(self):
        try:
            from t05_statistics import create_frame,evaluate,brier
        except ModuleNotFoundError:
            if os.environ.get('T09_REQUIRE_FROZEN') == '1':
                self.fail('T09_T05_SOURCE_REQUIRED_ON_PC')
            self.skipTest('Frozen T05 source absent in isolated package; required on target PC')
        rng=np.random.default_rng(42)
        ncal,ntest=140,140
        def sample(n,tag):
            scores=rng.normal(size=n)
            cats=rng.choice(['neither','AF_only','AFL_only','both'],size=n,p=[.3,.3,.3,.1])
            manifest={};ss={}
            for i,(cat,s) in enumerate(zip(cats,scores)):
                rid=f'{tag}{i:04d}'
                manifest[rid]=dict(af_rule_AF=int(cat in ('AF_only','both')),
                    af_rule_AFAFL=int(cat!='neither'),category_v2=cat,sex='Male' if i%2 else 'Female')
                score=dict()
                for model,bias in (('M1',-.2),('M2',.1),('M3',0.)):
                    logit=float(s+bias);score[f'{model}_AF_logit']=repr(logit)
                    score[f'{model}_AF_probability']=repr(float(expit(logit)))
                ss[rid]=score
            return create_frame(manifest,ss)
        cal=sample(ncal,'c');test=sample(ntest,'t');thr={'M1':0.,'M2':0.,'M3':0.}
        point,_=evaluate(cal,test,thr,full_cell_diagnostics=False,sex=False)
        s=cal.s['M3'];st=test.s['M3'];q={}
        for lab in ('AF','ALL'):
            model=LogisticRegression(penalty=None,solver='lbfgs',max_iter=1000,tol=1e-10)
            model.fit(s.reshape(-1,1),cal.y[lab]);q[lab]=expit(model.intercept_[0]+model.coef_[0,0]*st)
        ya=test.y['ALL'];pm=np.mean((q['AF']-ya)**2)-np.mean((q['ALL']-ya)**2)
        af0=np.mean(cal.y['AF']);all0=np.mean(cal.y['ALL'])
        pn=np.mean((af0-ya)**2)-np.mean((all0-ya)**2)
        self.assertAlmostEqual(point['M3.E'],pm-pn,delta=1e-12)

if __name__=='__main__':unittest.main()
