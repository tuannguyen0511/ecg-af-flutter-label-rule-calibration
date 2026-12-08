"""Shared physical-unit waveform, QRS RR and fold-only z-score processing."""
from __future__ import annotations
import contextlib, io, math, os, re
from pathlib import Path
import numpy as np
from t04_common import LEADS,checked_lead_order,sha,sha_raw,safe_write,read_csv,csv_bytes

EXPECTED_FS=500.; EXPECTED_SAMPLES=5000; EXPECTED_LEADS=12

def record_stem(root,rel,kind='lsas'):
    raw=Path(root).resolve()
    rel=str(rel).replace('\\','/')
    if not rel or rel.startswith('/') or ':' in rel or '..' in Path(rel).parts:raise RuntimeError('UNSAFE_SIGNAL_REL_PATH')
    stem=(raw/rel).resolve()
    if not stem.is_relative_to(raw):raise RuntimeError('SIGNAL_OUTSIDE_RAW_ROOT')
    if stem.suffix.lower()=='.hea':stem=stem.with_suffix('')
    if not stem.with_suffix('.hea').is_file():raise RuntimeError('SIGNAL_HEADER_MISSING '+str(stem))
    return stem

def ptb_raw_stem(raw,filename_hr):
    results=sorted(Path(raw).rglob('ptbxl_database.csv'))
    if len(results)!=1:raise RuntimeError('PTB_CSV_NOT_UNIQUE')
    return record_stem(results[0].parent,filename_hr,'ptb')

def load_physical(stem):
    import wfdb
    rec=wfdb.rdrecord(str(stem),physical=True)
    p=np.asarray(rec.p_signal,dtype=np.float64)
    if p.shape!=(EXPECTED_SAMPLES,EXPECTED_LEADS) or abs(float(rec.fs)-EXPECTED_FS)>1e-8:
        raise RuntimeError('SIGNAL_UNEXPECTED_SHAPE_FS '+str(stem)+' '+str(p.shape)+' '+str(rec.fs))
    idx=checked_lead_order(rec.sig_name)
    if len(rec.units)!=12:raise RuntimeError('LEAD_UNITS_MISSING')
    x=p[:,idx]
    units=[str(rec.units[j]).strip().lower().replace('μ','u').replace('µ','u') for j in idx]
    factors={'mv':1.,'uv':0.001,'v':1000.}
    if any(u not in factors for u in units):raise RuntimeError('LEAD_UNIT_NOT_CONVERTIBLE_TO_MV '+str(units))
    for j,u in enumerate(units):x[:,j]*=factors[u]
    return x

def median_center(x):
    x=np.asarray(x,dtype=np.float64)
    finite=np.isfinite(x); med=np.zeros(12)
    for j in range(12):
        a=x[finite[:,j],j]
        med[j]=float(np.median(a)) if a.size else 0.
    return x-med[None,:]

def rr_features(phys):
    import wfdb
    from wfdb import processing
    features={'median_hr':float('nan'),'sd_rr':float('nan'),'rmssd':float('nan'),'cv_rr':float('nan'),'qrs_fail':1,'qrs_lead':''}
    for j in (1,10):  # lead II then V5 using canonical LEADS order
        source=np.asarray(phys[:,j],dtype=np.float64)
        if not np.isfinite(source).all():
            finite=source[np.isfinite(source)]
            fill=float(np.median(finite)) if finite.size else 0.
            source=np.nan_to_num(source,nan=fill,posinf=fill,neginf=fill)
        try:
            # Prevent high-volume xqrs log writes. The algorithm and parameters are not changed.
            with contextlib.redirect_stdout(io.StringIO()):beats=np.asarray(processing.xqrs_detect(sig=source,fs=500,verbose=False))
        except Exception:beats=np.array([],dtype=int)
        if len(beats)<4:continue
        rr=np.diff(beats).astype(float)/500.
        if rr.size<3 or np.any(rr<=0):continue
        mr=float(np.median(rr));sr=float(np.std(rr,ddof=0));rmssd=float(np.sqrt(np.mean(np.diff(rr)**2)))
        features.update(median_hr=float(np.median(60./rr)),sd_rr=sr,rmssd=rmssd,cv_rr=sr/float(np.mean(rr)),
                        qrs_fail=0,qrs_lead=LEADS[j])
        return features
    return features

def signal_features(stem):
    x=load_physical(stem)
    features=rr_features(x)
    features['nonfinite_count']=int(np.count_nonzero(~np.isfinite(x)))
    features['nonfinite_record']=int(features['nonfinite_count']>0)
    return features

def scaling_batch_stats(stems):
    # Welford-equivalent merged per-record moments on median-removed physical signal,
    # using only original training folds 1..8.
    n=np.zeros(12,dtype=np.int64);s=np.zeros(12,dtype=np.float64);sq=np.zeros(12,dtype=np.float64)
    for stem in stems:
        x=median_center(load_physical(stem));finite=np.isfinite(x)
        n+=np.sum(finite,axis=0)
        s+=np.sum(np.where(finite,x,0),axis=0)
        sq+=np.sum(np.where(finite,x*x,0),axis=0)
    if np.any(n==0):raise RuntimeError('TRAIN_FOLD_1_8_LEAD_ALL_NONFINITE')
    mu=s/n;var=np.maximum(sq/n-mu**2,0);sd=np.sqrt(var)
    if np.any(sd<=0) or not np.isfinite(sd).all():raise RuntimeError('TRAIN_STANDARD_DEVIATION_ZERO_OR_NONFINITE')
    return mu,sd,n

def apply_scaler(raw,mu,sd):
    x=median_center(raw)
    if np.asarray(mu).shape!=(12,) or np.asarray(sd).shape!=(12,):raise RuntimeError('INVALID_SCALER')
    x=(x-np.asarray(mu)[None,:])/np.asarray(sd)[None,:]
    affected=int(not np.isfinite(x).all())
    x=np.nan_to_num(x,nan=0.,posinf=0.,neginf=0.).astype(np.float32)
    return x.T.copy(),affected

def summarize_feature_qc(rows):
    from collections import defaultdict
    d=defaultdict(list)
    for row in rows:d[(row['dataset'],row['label_group'])].append(row)
    return [{'dataset':a,'label_group':b,'N':len(rec),
             'QRS_FAIL':sum(int(r['qrs_fail']) for r in rec),
             'nan_affected_records':sum(int(r['nonfinite_record']) for r in rec),
             'qrs_fail_rate':f'{sum(int(r["qrs_fail"]) for r in rec)/len(rec):.12f}' if rec else 'NA'}
             for (a,b),rec in sorted(d.items())]
