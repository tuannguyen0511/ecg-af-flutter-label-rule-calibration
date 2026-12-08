"""A5 reuse in memory, N1 adapter, full-precision paired-bootstrap H3."""
import numpy as np
from scipy.special import expit
from t12a_guard import req,log,csv_blob
MODELS=('M3','M1','M2','M4','M5','M3-CPSC')
COLS={m:('M3CPSC' if m=='M3-CPSC' else m)+'_AF' for m in MODELS}
RULE='z = (E_test - E_cf)/sqrt(V_cf + V_test); confirmed if |z| <= 1.96 and same sign'

def score_join(rows,meta,models):
    from t12a_guard import unique
    d=unique(rows,'record_id');req(set(d)==set(meta),'SCORE_IDS');req(all(d[r]['category_v2']==meta[r]['category'] for r in d),'SCORE_CATEGORY')
    for m in models:
        k=COLS[m];s=np.array([float(d[r][k+'_logit']) for r in d]);p=np.array([float(d[r][k+'_probability']) for r in d]);req(np.isfinite(s).all() and np.isfinite(p).all() and np.max(np.abs(expit(s)-p))<=1e-8,'SCORE_PROBABILITY '+m)
    return d

def frame(meta,scores):
    from t05_statistics import create_frame
    mm={r:dict(record_id=r,af_rule_AF=v['y_AF'],af_rule_AFAFL=v['y_ALL'],category_v2=v['category'],sex='Unknown') for r,v in meta.items()}
    return create_frame(mm,scores)

def h3row(m,point,vals,h,requested):
    x=np.asarray(vals,dtype=float);x=x[np.isfinite(x)];req(len(x)>=2 and len(x)>=.99*requested,'H3_INVALID '+m);lo,hi=np.percentile(x,[2.5,97.5],method='linear');vt=float(np.var(x,ddof=1));ec=float(h['E_cf']);vc=float(h['V_cf']);req(vc>=0 and np.isfinite([point,ec,vc,vt]).all() and vc+vt>0,'H3_VARIANCE '+m);z=(point-ec)/np.sqrt(vc+vt);same=bool(np.sign(point)==np.sign(ec) and point!=0)
    return dict(model=m,role='CONFIRMATORY' if m=='M3' else 'SECONDARY',E_test=point,V_test=vt,E_test_CI_low_95=float(lo),E_test_CI_high_95=float(hi),E_cf=ec,V_cf=vc,E_cf_CI_low_95=float(h['CI_low_95']),E_cf_CI_high_95=float(h['CI_high_95']),z=float(z),same_sign=str(same).upper(),status='CONFIRMED' if abs(z)<=1.96 and same else 'NOT_CONFIRMED',bootstrap_requested=requested,bootstrap_valid=len(x),bootstrap_invalid=requested-len(x),H3_rule=RULE)

def analyze(cm,tm,cs,ts,thresholds,h3,B=2000,budget=200):
    import t05_statistics as st,t05_analyze as an
    from t11c_fit import fit,FitFailed
    from t11c_h3 import endpoint
    ca,te=frame(cm,cs),frame(tm,ts);audit=dict(lbfgs_fits=0,irls_fits=0,failed_fits=0);capture={}
    def n1(y,s):
        try:return fit(s,y,audit)
        except FitFailed as e:raise st.InvalidResample('N1_'+str(e)) from e
    old1,old2,old3=st.fit_linear,an.fit_linear,an.estimates_and_bootstrap
    def cap(*a,**k):
        z=old3(*a,**k);capture['r']=z;return z
    st.fit_linear=an.fit_linear=n1;an.estimates_and_bootstrap=cap
    try:blobs,invalid=an.build_files(ca,te,thresholds,replicates=B,budget_repeats=budget)
    finally:st.fit_linear,an.fit_linear,an.estimates_and_bootstrap=old1,old2,old3
    point,_,series,_,bad=capture['r'];req(bad==invalid and invalid<=.01*B,'A5_INVALID');result=[];reps=[]
    for m in ('M3','M1','M2'):
        v=series[m+'.E'];result.append(h3row(m,point[m+'.E'],v,h3[m],B));reps.extend(dict(model=m,replicate=i+1,E_test=float(e) if np.isfinite(e) else 'NA',status='VALID' if np.isfinite(e) else 'INVALID_A5') for i,e in enumerate(v))
    # A5 paired resampling: identical sorted ID order and seed; extra models use same draws.
    extra=('M4','M5','M3-CPSC');s={m:np.array([float(cs[r][COLS[m]+'_logit']) for r in ca.ids]) for m in extra};t={m:np.array([float(ts[r][COLS[m]+'_logit']) for r in te.ids]) for m in extra};a,l=ca.y['AF'],ca.y['ALL'];y=te.y['ALL'];p={m:endpoint(s[m],a,l,t[m],y,audit) for m in extra};v={m:[] for m in extra};rng=np.random.default_rng(20261120)
    for j in range(B):
        ic=rng.integers(0,len(ca),size=len(ca));it=rng.integers(0,len(te),size=len(te))
        for m in extra:
            reason=''
            try:e=endpoint(s[m][ic],a[ic],l[ic],t[m][it],y[it],audit)
            except FitFailed as exc:e=np.nan;reason=str(exc)
            v[m].append(e);reps.append(dict(model=m,replicate=j+1,E_test=float(e) if np.isfinite(e) else 'NA',status='VALID' if np.isfinite(e) else 'FIT_FAILED '+reason));req(sum(not np.isfinite(q) for q in v[m])<=.01*B,'SECONDARY_FIT_FAILURE_GATE '+m)
        if (j+1)%100==0:log('T12A_H3_SECONDARY_BOOTSTRAP',j+1,B)
    result.extend(h3row(m,p[m],v[m],h3[m],B) for m in extra)
    out={'mimic_'+k:v for k,v in blobs.items()};out['h3_result.csv']=csv_blob(result);out['h3_test_bootstrap.csv']=csv_blob(reps);out['n1_fit_audit.csv']=csv_blob([audit]);return out
