"""Source-test metrics; no waveform access."""
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score, average_precision_score
from t11d_fit import fit, FitFailed

CPSC_KEYS=('AUROC_AF','AUPRC_AF','Brier_AF','Sensitivity_AF','Specificity_AF')
PTB_KEYS=('AUROC_AF','AUPRC_AF','Brier_AF','Calibration_intercept_AF','Calibration_slope_AF','AUROC_AFLT')

def metrics(y,z,source,threshold=None):
    y=np.asarray(y);z=np.asarray(z);a=y[:,0];s=z[:,0];p=expit(s)
    out={'Brier_AF':float(np.mean((p-a)**2))}
    if len(np.unique(a))==2:
        out.update(AUROC_AF=float(roc_auc_score(a,s)),AUPRC_AF=float(average_precision_score(a,s)))
        if source=='PTBXL':
            try:out['Calibration_intercept_AF'],out['Calibration_slope_AF']=fit(s,a)
            except FitFailed:pass
    if source=='CPSC':
        pred=s>=threshold
        if np.any(a==1):out['Sensitivity_AF']=float(pred[a==1].mean())
        if np.any(a==0):out['Specificity_AF']=float((~pred[a==0]).mean())
    elif len(np.unique(y[:,1]))==2:out['AUROC_AFLT']=float(roc_auc_score(y[:,1],z[:,1]))
    return out

def patient_groups(ids):
    d={}
    for i,k in enumerate(ids):
        if not str(k).strip():raise RuntimeError('T11D_EMPTY_PATIENT_ID')
        d.setdefault(str(k),[]).append(i)
    return [np.asarray(d[k],int) for k in sorted(d)]

def draw(rng,n,groups=None):
    if groups is None:return rng.integers(0,n,n)
    return np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))])

def analyze(y,preds,source,patients=None,threshold=None,B=2000,seed=20261130,progress=None):
    y=np.asarray(y);n=len(y);keys=CPSC_KEYS if source=='CPSC' else PTB_KEYS
    if source not in ('CPSC','PTBXL') or (source=='PTBXL' and patients is None):raise RuntimeError('T11D_METRIC_SCOPE')
    if y.shape!=(n,2) or not np.isin(y,[0,1]).all():raise RuntimeError('T11D_LABELS')
    groups=None if patients is None else patient_groups(patients)
    if patients is not None and len(patients)!=n:raise RuntimeError('T11D_PATIENT_COUNT')
    points={};boots={}
    for name,z in preds.items():
        if z.shape!=(n,2) or not np.isfinite(z).all():raise RuntimeError('T11D_SCORE_SHAPE')
        points[name]=metrics(y,z,source,threshold);boots[name]={k:[] for k in keys}
    rng=np.random.default_rng(seed)
    for b in range(B):
        ix=draw(rng,n,groups)
        for name,z in preds.items():
            v=metrics(y[ix],z[ix],source,threshold)
            for k in keys:
                if k in v and np.isfinite(v[k]):boots[name][k].append(v[k])
        if progress and (b+1)%100==0:progress(b+1,B)
    rows=[]
    for name in preds:
        for k in keys:
            values=boots[name][k];valid=len(values)
            if k not in points[name] or not np.isfinite(points[name][k]) or valid<.99*B:raise RuntimeError(f'T11D_METRIC_INVALID {name} {k} valid={valid}/{B}')
            lo,hi=np.percentile(values,[2.5,97.5]);rows.append(dict(model=name,source=source,metric=k,estimate=points[name][k],ci_low=float(lo),ci_high=float(hi),n_records=n,n_patients=len(groups) if groups is not None else '',bootstrap_unit='patient_id' if groups is not None else 'record_id',bootstrap_seed=seed,bootstrap_valid=valid,bootstrap_invalid=B-valid,threshold_logit=threshold if source=='CPSC' and k in ('Sensitivity_AF','Specificity_AF') else '',provenance='T11D_SOURCE_TEST_ONCE',reference_row_json=''))
    return rows
