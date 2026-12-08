"""M1/M2 and upstream xresnet1d101 model loader, metrics and patient bootstrap."""
from __future__ import annotations
import math,os,random,sys,hashlib
import numpy as np
from t04_common import GIT_COMMIT

def seed_all(seed=20261120):
    random.seed(seed);np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
        if hasattr(torch.backends.cuda.matmul,'allow_tf32'):torch.backends.cuda.matmul.allow_tf32=False
    except ImportError:pass

def import_upstream_xresnet(repo_root):
    """Verify archive-extracted upstream reference, then load pure-PyTorch port.

    The official source files are checked against Git blob IDs of the pinned
    benchmark commit. No fastai dependency or altered architecture is allowed.
    """
    from pathlib import Path
    from t04_e1_support import COMMIT, FILES
    from t04_xresnet1d import xresnet1d101,independent_upstream_param_count
    repo=Path(repo_root)
    if not repo.is_dir():raise RuntimeError('UPSTREAM_REFERENCE_REPO_NOT_FOUND')
    for rel,expected in FILES.items():
        source=repo/rel
        if not source.is_file():raise RuntimeError('UPSTREAM_MODEL_SOURCE_MISSING '+rel)
        data=source.read_bytes()
        actual=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        if actual!=expected:raise RuntimeError('UPSTREAM_MODEL_BLOB_MISMATCH '+rel)
    if (repo/'T04_VERIFIED_COMMIT.txt').read_text(encoding='ascii').strip()!=COMMIT or COMMIT!=GIT_COMMIT:
        raise RuntimeError('UPSTREAM_COMMIT_RECEIPT_MISMATCH')
    archive_sha=(repo/'T04_ARCHIVE_SHA256.txt').read_text(encoding='ascii').strip()
    if len(archive_sha)!=64 or any(k not in '0123456789abcdef' for k in archive_sha):
        raise RuntimeError('UPSTREAM_ARCHIVE_SHA256_RECEIPT_INVALID')
    model=xresnet1d101(input_channels=12,num_classes=2)
    expected=independent_upstream_param_count(12,2)
    actual=sum(p.numel() for p in model.parameters())
    if actual!=expected:
        raise RuntimeError('XRESNET_PARAM_COUNT_MISMATCH port='+str(actual)+' analytical='+str(expected))
    return model

def auc_metrics(y,logit):
    from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
    from scipy.special import expit
    y=np.asarray(y,dtype=int);z=np.asarray(logit,dtype=float)
    if len(np.unique(y))!=2:return {'AUROC':float('nan'),'AUPRC':float('nan'),'Brier':float('nan')}
    p=expit(z)
    return {'AUROC':float(roc_auc_score(y,p)),'AUPRC':float(average_precision_score(y,p)),
            'Brier':float(brier_score_loss(y,p))}

def cal_intercept_slope(y,logit):
    # Unpenalized MLE for calibration-in-the-large/intercept and slope on raw logits.
    from scipy.optimize import minimize
    from scipy.special import expit
    y=np.asarray(y,dtype=float);x=np.asarray(logit,dtype=float)
    if len(np.unique(y))!=2 or not np.isfinite(x).all():return (float('nan'),float('nan'))
    def obj(ab):
        z=ab[0]+ab[1]*x
        return np.logaddexp(0,z).sum() - y.dot(z)
    res=minimize(obj,[0.,1.],method='BFGS',options={'maxiter':500})
    if not res.success or not np.isfinite(res.x).all():return (float('nan'),float('nan'))
    return tuple(float(z) for z in res.x)

def youden_threshold(y,logit):
    from sklearn.metrics import roc_curve
    from scipy.special import expit
    y=np.asarray(y,dtype=int);z=np.asarray(logit,dtype=float)
    if len(set(y))!=2:raise RuntimeError('YOUDEN_REQUIRES_TWO_CLASSES')
    fpr,tpr,cut=roc_curve(y,z,drop_intermediate=False)
    valid=np.isfinite(cut)
    if not np.any(valid):raise RuntimeError('NO_FINITE_YOUDEN_THRESHOLD')
    scores=tpr-fpr;best=np.max(scores[valid]);idx=np.flatnonzero(valid & np.isclose(scores,best,atol=1e-12))
    # ROC returns thresholds high-to-low, tie picks highest finite decision threshold.
    z_cut=float(cut[idx[0]])
    return {'threshold_logit':z_cut,'threshold_probability':float(expit(z_cut)),
            'youden_j':float(best)}

def patient_bootstrap(y,logit,patients,n=2000,seed=20261120):
    # Patient grouped; any invalid single-class resample recorded as NA, never silently replaced.
    y=np.asarray(y,dtype=int);z=np.asarray(logit,dtype=float);ids=np.asarray(patients,dtype=str)
    groups={k:np.where(ids==k)[0] for k in sorted(set(ids))}
    keys=list(groups);rng=np.random.default_rng(seed)
    keys_idx=np.arange(len(keys))
    series={'AUROC':[],'AUPRC':[],'Brier':[],'calibration_intercept':[],'calibration_slope':[]}
    for _ in range(n):
        sample=rng.choice(keys_idx,size=len(keys),replace=True)
        ix=np.concatenate([groups[keys[i]] for i in sample]);yy=y[ix];zz=z[ix]
        met=auc_metrics(yy,zz);inter,sl=cal_intercept_slope(yy,zz)
        for k in ('AUROC','AUPRC','Brier'):series[k].append(met[k])
        series['calibration_intercept'].append(inter);series['calibration_slope'].append(sl)
    return {k:(float(np.percentile(a,2.5)) if len(a:=np.asarray([x for x in vals if np.isfinite(x)])) else float('nan'),
               float(np.percentile(a,97.5)) if len(a) else float('nan'),
               n-len(a)) for k,vals in series.items()}

def model_report_metrics(name,fold,y,logit,patients,ci=2000,seed=20261120):
    met=auc_metrics(y,logit);intcp,slope=cal_intercept_slope(y,logit)
    met.update(calibration_intercept=intcp,calibration_slope=slope)
    ci_results=patient_bootstrap(y,logit,patients,n=ci,seed=seed)
    return [dict(model=name,fold=fold,metric=k,value=f'{v:.12g}' if np.isfinite(v) else 'NA',
                 ci_low=f'{ci_results[k][0]:.12g}' if np.isfinite(ci_results[k][0]) else 'NA',
                 ci_high=f'{ci_results[k][1]:.12g}' if np.isfinite(ci_results[k][1]) else 'NA',
                 bootstrap_resamples=ci,bootstrap_invalid=ci_results[k][2]) for k,v in met.items()]

def design_features(rows,median=None,which='M2'):
    cols=['median_hr'] if which=='M1' else ['median_hr','sd_rr','rmssd','cv_rr']
    values=np.asarray([[float(r.get(k) or 'nan') for k in cols] for r in rows],dtype=np.float64)
    missing=~np.isfinite(values)
    if median is None:
        median=np.nanmedian(np.where(missing,np.nan,values),axis=0)
        if not np.isfinite(median).all():raise RuntimeError('TRAIN_FEATURE_ALL_MISSING')
    data=np.where(missing,np.asarray(median)[None,:],values)
    if which=='M2':data=np.column_stack([data,np.asarray([int(r['qrs_fail']) for r in rows])])
    return data,np.asarray(median)
