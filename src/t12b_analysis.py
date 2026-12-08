"""T12B prespecified secondary analysis, saved scores only. A5 definitions via frozen T05."""
import numpy as np
from scipy.special import expit
from t11c_fit import fit, FitFailed
from t05_statistics import brier,fit_offset,InvalidResample
from t05_analyze import summary
from t09_pool import dl
MODELS=('M3','M4','M5','M3-CPSC')
EXTRA=MODELS[1:]
COL={m:('M3CPSC' if m=='M3-CPSC' else m)+'_AF' for m in MODELS}
COHORTS=('LSAS','SPH','GEORGIA')

def req(v,msg):
    if not v:raise RuntimeError('T12B_'+msg)

def arrays(meta,scores,models=MODELS):
    ids=sorted(meta);req(set(ids)==set(scores),'SCORE_IDS')
    a=np.array([int(meta[r]['y_AF']) for r in ids],dtype=np.int8);l=np.array([int(meta[r]['y_ALL']) for r in ids],dtype=np.int8)
    req(np.isin(a,[0,1]).all() and np.isin(l,[0,1]).all() and np.all(a<=l),'LABELS')
    req(all(scores[r]['category_v2']==meta[r]['category'] for r in ids),'SCORE_CATEGORY')
    s={}
    for m in models:
        k=COL[m];z=np.array([float(scores[r][k+'_logit']) for r in ids]);p=np.array([float(scores[r][k+'_probability']) for r in ids]);req(np.isfinite(z).all() and np.isfinite(p).all() and np.all((p>=0)&(p<=1)) and np.max(abs(expit(z)-p))<=1e-8,'SCORE_PROB '+m);s[m]=z
    return a,l,s

def point(cal,test,audit,models=MODELS,offset=False):
    a,l,s=cal;at,lt,t=test
    if any(len(np.unique(y))!=2 for y in (a,l,at,lt)):raise FitFailed('CLASS_ABSENT')
    pn=brier(np.full(len(lt),a.mean()),lt)-brier(np.full(len(lt),l.mean()),lt);res={};pred={}
    for m in models:
        if offset:
            q=expit(fit_offset(a,s[m])+t[m]);r=expit(fit_offset(l,s[m])+t[m])
        else:
            ac,bc=fit(s[m],a,audit);al,bl=fit(s[m],l,audit);q=expit(ac+bc*t[m]);r=expit(al+bl*t[m])
        c1,c2,c3=brier(q,at),brier(q,lt),brier(r,lt);pm=c2-c3;e=pm-pn
        for k,v in dict(C1=c1,C2=c2,C3=c3,P_model=pm,P_null=pn,E=e,E_over_P_null=e/pn if abs(pn)>1e-15 else np.nan).items():res[m+'.'+k]=v
        pred[m]=(q,r)
    for m in models:
        if m=='M3':continue
        for c in ('C1','C2','C3'):res['D_M3_minus_'+m+'.'+c]=res['M3.'+c]-res[m+'.'+c]
    return res,pred

def take(x,i):return x[0][i],x[1][i],{m:s[i] for m,s in x[2].items()}
def reversal(c1,c2):
    lo1,hi1=map(float,c1);lo2,hi2=map(float,c2)
    return (lo1>0 and hi2<0) or (hi1<0 and lo2>0)

def secondary(co,cal,test,B=2000):
    audit=dict(lbfgs_fits=0,irls_fits=0,failed_fits=0);p,_=point(cal,test,audit);series={k:[] for k in p};rng=np.random.default_rng(20261120);bad=0;reps=[]
    for j in range(B):
        ic=rng.integers(0,len(cal[0]),size=len(cal[0]));it=rng.integers(0,len(test[0]),size=len(test[0]));reason=''
        try:v,_=point(take(cal,ic),take(test,it),audit)
        except (FitFailed,InvalidResample,ValueError,FloatingPointError,OverflowError) as exc:
            bad+=1;reason=str(exc);v={k:np.nan for k in p};req(bad<=.01*B,'BOOTSTRAP_FAILURE_GATE '+co)
        for k in p:series[k].append(v[k])
        for m in MODELS:reps.append(dict(cohort=co,model=m,replicate=j+1,status='INVALID' if reason else 'VALID',reason=reason,E=v[m+'.E'] if not reason else 'NA'))
        if (j+1)%100==0:print('T12B_BOOTSTRAP',co,j+1,B,'INVALID',bad,flush=True)
    endpoints=[];between=[];pool=[]
    def row(k):
        a=summary(k,p,series,B-bad,bad);a['bootstrap_valid']=int(np.isfinite(series[k]).sum());a['bootstrap_invalid']=B-a['bootstrap_valid'];return a
    for m in EXTRA:
        for k in ('P_model','P_null','E','E_over_P_null'):
            r=row(m+'.'+k);endpoints.append(dict(cohort=co,model=m,quantity=k,status='SECONDARY',n_cal=len(cal[0]),n_test=len(test[0]),**r))
        v=np.asarray(series[m+'.E']);v=v[np.isfinite(v)];req(len(v)>1,'VARIANCE');var=float(np.var(v,ddof=1));req(var>0 and np.isfinite(var),'VARIANCE');pool.append(dict(cohort=co,model=m,E=p[m+'.E'],variance=var,**{k:row(m+'.E')[k] for k in ('ci_low_95','ci_high_95','bootstrap_valid','bootstrap_invalid')}))
        rr=[row('D_M3_minus_'+m+'.'+c) for c in ('C1','C2','C3')];rev=reversal((rr[0]['ci_low_95'],rr[0]['ci_high_95']),(rr[1]['ci_low_95'],rr[1]['ci_high_95']))
        for c,r in zip(('C1','C2','C3'),rr):between.append(dict(cohort=co,model_a='M3',model_b=m,cell=c,rank_reversal_C1_C2='YES' if rev else 'NO',status='SECONDARY',**r))
    return endpoints,between,pool,reps,dict(cohort=co,**audit,bootstrap_requested=B,bootstrap_invalid=bad)

def decompose(co,cal,test):
    rows=[];audit=dict(lbfgs_fits=0,irls_fits=0,failed_fits=0)
    for off in (False,True):
        p,pr=point(cal,test,audit,models=('M3',),offset=off);q,r=pr['M3'];g=r-q;y=test[1];pn=p['M3.P_null'];info=float(np.mean(g*g)-pn);misfit=float(2*np.mean(g*(y-r)));e=p['M3.E'];err=abs(info+misfit-e);req(err<1e-12,'DECOMPOSITION_IDENTITY '+co)
        rows.append(dict(cohort=co,model='M3',variant='intercept_only' if off else 'intercept_slope',status='EXPLORATORY',n_cal=len(cal[0]),n_test=len(y),P_model=p['M3.P_model'],P_null=pn,E=e,mean_g_squared=float(np.mean(g*g)),info=info,misfit=misfit,identity_abs_error=err))
    return rows

def pooling(rows):
    out=[]
    for m in EXTRA:
        rr=[next(r for r in rows if r['model']==m and r['cohort']==c) for c in COHORTS];d=dl([r['E'] for r in rr],[r['variance'] for r in rr]);out.append(dict(model=m,cohorts='LSAS;SPH;GEORGIA',status='SECONDARY',**{k:v for k,v in d.items() if k not in ('weights_fixed','weights_random','h2_ci_excludes_zero')},**{'weight_'+c:w for c,w in zip(COHORTS,d['weights_random'])}))
    return out
