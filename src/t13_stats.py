"""Fixed A9 statistical analysis. No model fit on LSAS."""
import warnings
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score, roc_curve
from t13_io import req
SEED=20261130; B=2000

def fit(x,y):
    x=np.asarray(x,dtype=float); y=np.asarray(y,dtype=int)
    req(len(x)==len(y) and np.isfinite(x).all() and set(y)=={0,1},'FIT_INPUT')
    mu=x.mean(axis=0);sd=x.std(axis=0,ddof=0)
    req(np.all(sd>0),'ZERO_TRAIN_SD')
    # scikit-learn 1.2+ penalty=None; fixed order specifies no penalty.
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        m=LogisticRegression(penalty=None,solver='lbfgs',max_iter=10000,class_weight=None)
        m.fit((x-mu)/sd,y)
    req(m.classes_.tolist()==[0,1] and np.isfinite(m.coef_).all() and np.isfinite(m.intercept_).all(),'FIT_RESULT')
    return dict(mean=mu.tolist(),sd=sd.tolist(),coefficients=m.coef_[0].tolist(),intercept=float(m.intercept_[0]),n_iter=int(m.n_iter_[0]),n_train=len(y))

def predict(rule,x):
    return expit(((np.asarray(x)-np.asarray(rule['mean']))/np.asarray(rule['sd']))@np.asarray(rule['coefficients'])+rule['intercept'])

def oof(x,y,fold):
    p=np.full(len(y),np.nan);fits=[]
    for f in range(1,10):
        a=fold!=f;b=fold==f;req(b.any(),'NO_VALID_FEATURES_IN_FOLD '+str(f))
        r=fit(x[a],y[a]);p[b]=predict(r,x[b]);fits.append(dict(fold=f,n_val=int(b.sum()),**r))
    req(np.isfinite(p).all(),'OOF_INCOMPLETE');return p,fits

def youden(y,p):
    fpr,tpr,thresholds=roc_curve(y,p,drop_intermediate=False)
    j=tpr-fpr;best=np.max(j)
    # Calculate ties exactly using integer numerator of J, rather than rounding.
    pos=int(np.sum(y==1));neg=int(np.sum(y==0));tp=np.rint(tpr*pos).astype(np.int64);fp=np.rint(fpr*neg).astype(np.int64)
    score=tp*neg-fp*pos;idx=np.flatnonzero(score==score.max());v=float(np.min(thresholds[idx]));req(np.isfinite(v),'YOUDEN_THRESHOLD')
    return v

def auc_ci(y,p,clusters=None,b=B,seed=SEED):
    """Ordinary patient-cluster or record-level bootstrap, retaining tied scores.
    Invalid single-class draws are counted, not replaced. Weighted pair-count AUC.
    """
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float);req(len(y)==len(p) and set(y)=={0,1} and np.isfinite(p).all(),'AUC_INPUT')
    if clusters is None:clusters=np.arange(len(y))
    ids,inv=np.unique(np.asarray(clusters),return_inverse=True);_,rank=np.unique(p,return_inverse=True)
    k=len(ids);nb=int(rank.max())+1;pos=y==1;neg=~pos;rng=np.random.default_rng(seed);aucs=[]
    for _ in range(b):
        counts=np.bincount(rng.integers(0,k,size=k),minlength=k)[inv]
        wp=np.bincount(rank[pos],weights=counts[pos],minlength=nb);wn=np.bincount(rank[neg],weights=counts[neg],minlength=nb)
        n1=wp.sum();n0=wn.sum()
        if n1==0 or n0==0:continue
        aucs.append(float(np.dot(wp,np.cumsum(wn)-.5*wn)/(n1*n0)))
    req(len(aucs)>0,'BOOTSTRAP_ALL_INVALID')
    lo,hi=np.percentile(aucs,[2.5,97.5]);return dict(auc=float(roc_auc_score(y,p)),ci95=[float(lo),float(hi)],bootstrap_requested=b,bootstrap_valid=len(aucs),bootstrap_invalid=b-len(aucs),n=len(y),n_positive=int(pos.sum()),n_clusters=k)

def proportions(p,threshold,b=B,seed=SEED):
    a=np.asarray(p)>=threshold;n=len(a);req(n>0,'GROUP_NO_VALID_FEATURES')
    rng=np.random.default_rng(seed);v=np.empty(b)
    for i in range(b):v[i]=a[rng.integers(0,n,size=n)].mean()
    lo,hi=np.percentile(v,[2.5,97.5]);return dict(n_valid=n,n_af_like=int((~a).sum()),n_afl_like=int(a.sum()),p_af_like=float((~a).mean()),p_afl_like=float(a.mean()),ci_af_like=[float(1-hi),float(1-lo)],ci_afl_like=[float(lo),float(hi)],bootstrap_requested=b,bootstrap_valid=b)
