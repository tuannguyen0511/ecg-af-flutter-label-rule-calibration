import csv,io
import numpy as np
from scipy.special import expit
from t11c_fit import fit,FitFailed
from t11c_io import req
MODELS=('M3','M1','M2','M4','M5','M3-CPSC')
RULE='z = (E_test - E_cf)/sqrt(V_cf + V_test); confirmed if |z| <= 1.96 and same sign'
def audit():return dict(lbfgs_fits=0,irls_fits=0,failed_fits=0)
def partition(y,rng):
    parts=[np.array_split(rng.permutation(np.flatnonzero(y==v)),5) for v in (0,1)]
    return [np.sort(np.concatenate([p[k] for p in parts])) for k in range(5)]
def endpoint(s,a,l,t,y,au):
    aa,ab=fit(s,a,au);la,lb=fit(s,l,au);qa=expit(aa+ab*t);ql=expit(la+lb*t)
    pm=float(np.mean((qa-y)**2)-np.mean((ql-y)**2));pn=float(np.mean((a.mean()-y)**2)-np.mean((l.mean()-y)**2));e=pm-pn;g=ql-qa;req(abs(e-(float(np.mean(g*g))-pn+float(2*np.mean(g*(y-ql)))))<1e-12,'H3_IDENTITY');return e
def crossfit(s,a,l,folds,au):
    ix=np.arange(len(l));vals=[]
    for hold in folds:
        tr=np.setdiff1d(ix,hold,assume_unique=True);req(len(hold)>0,'EMPTY_FOLD');vals.append(endpoint(s[tr],a[tr],l[tr],s[hold],l[hold],au))
    return float(np.mean(vals))
def blob(rows):
    f=io.StringIO(newline='');w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows);return f.getvalue().encode()
def analyze(scores,a,l,reps=2000,progress=None,fail_sink=None):
    fr=np.random.default_rng(20261126);br=np.random.default_rng(20261127);n=len(l);models=list(scores);fold=partition(l,fr);point={};pa={};good={m:[] for m in models};bad={m:0 for m in models};counts={m:audit() for m in models};rows=[]
    for m in models:
        pa[m]=audit();point[m]=crossfit(scores[m],a,l,fold,pa[m])
    for k in range(1,reps+1):
        ix=br.integers(0,n,size=n);a1=a[ix];l1=l[ix];fold=partition(l1,fr)
        for m in models:
            au=audit();reason='';state='VALID';v='NA'
            try:v=crossfit(scores[m][ix],a1,l1,fold,au);good[m].append(v)
            except FitFailed as e:state='FIT_FAILED';reason=str(e);bad[m]+=1
            for key in au:counts[m][key]+=au[key]
            rows.append(dict(model=m,replicate=k,E_cf=v,fit_status=state,reason=reason,**au))
            if bad[m]/reps>.01:
                if fail_sink:fail_sink(blob(rows))
                raise RuntimeError(f'T11C_H3_FIT_FAILURE_GATE {m} {bad[m]}/{reps}')
        if progress and (k%100==0 or k==reps):progress(k,bad)
    result=[]
    for m in models:
        req(len(good[m])>=2,'H3_TOO_FEW_VALID');lo,hi=np.percentile(good[m],[2.5,97.5],method='linear');result.append(dict(model=m,role='CONFIRMATORY' if m=='M3' else 'SECONDARY',E_cf=point[m],V_cf=float(np.var(good[m],ddof=1)),CI_low_95=float(lo),CI_high_95=float(hi),n_cal=n,requested=reps,valid=len(good[m]),failed=bad[m],point_lbfgs_fits=pa[m]['lbfgs_fits'],point_irls_fits=pa[m]['irls_fits'],**counts[m],H3_rule=RULE))
    return blob(result),blob(rows)
