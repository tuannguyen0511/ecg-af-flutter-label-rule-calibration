"""Frozen A6 fallback copied from the Director-supplied T08 source.
Use only when direct import fails; require 20 SPH calibration equivalence.
No modifications to the frozen source on disk.
"""
import re, numpy as np, yaml
from t07b_common import sha_file, verify_manifest, frozen_manifest_gate, raw_array_hash, canonical_digital_hash
from t04_common import checked_lead_order
from t04_signal import rr_features, apply_scaler
from t04_model import design_features
from t07b_sph import read_ecg
PROJECT='NCHU_5090_A03'

A6='02ff6b4a9748a51c33c67c27d50bcdfda5efbd14e88bcf37e70c62bdd7df60f7'

T07B='8bbba3c5b8be9c5dab78ab247110a971839529e4164549f9503bdf3e9e1c154d'

SCORE_FIELDS=['record_id','batch_1','category_v2','M1_AF_logit','M1_AF_probability','M2_AF_logit','M2_AF_probability','M3_AF_logit','M3_AF_probability','M3_AFLT_logit','M3_AFLT_probability']


def require(ok,msg):
    if not ok: raise RuntimeError('T08_'+msg)


def unique(rows,key='record_id'):
    d={r[key]:r for r in rows}; require(len(d)==len(rows) and '' not in d,'NONUNIQUE_OR_EMPTY_ID'); return d


def scope_guard(r,allowed,forbidden):
    require(r['split']=='calibration' and r['record_id'] in allowed and r['record_id'] not in forbidden,'TEST_OR_UNAUTHORIZED_WAVEFORM_BLOCKED')


def score_ids(scores,allowed,forbidden):
    ids=set(unique(scores)); require(ids==allowed and not ids&forbidden,'SCORE_ID_SET_MISMATCH')


def float32_first(x): return np.asarray(x,dtype=np.float32)


def qc(x):
    x=float32_first(x); require(x.dtype==np.float32 and x.shape==(5000,12),'QC_DTYPE_SHAPE')
    flat=clip=0
    for j in range(12):
        z=x[:,j]; z=z[np.isfinite(z)]
        if not len(z): continue
        flat+=int(np.std(z,dtype=np.float32)<1e-6)
        clip+=int(np.count_nonzero((z==z.min())|(z==z.max()))/len(z)>=0.01)
    return dict(nan=int(np.isnan(x).any()),flat=int(flat>0),clipping=int(clip>0),nonfinite=int(not np.isfinite(x).all()))


def gate(root,cfg):
    require(root.name==PROJECT,'PROJECT_CONTEXT_MISMATCH')
    state=root/'PROJECT_STATE.md'
    if state.exists():
        text=state.read_text(encoding='utf-8-sig'); tags=re.findall(r'(?im)^\s*(?:project_id|project\s*id)\s*[:=]\s*[`"\']?([\w-]+)',text)
        require(all(t==PROJECT for t in tags),'PROJECT_STATE_MISMATCH')
    require(sha_file(root/'plan/AMENDMENT_A6_EXTENSION_SPEC.md')==A6,'A6_HASH_MISMATCH')
    for rel,h in cfg['frozen_source_hashes'].items(): require(sha_file(root/rel)==h,'FROZEN_SOURCE_HASH_MISMATCH '+rel)
    receipts=frozen_manifest_gate(root); verify_manifest(root/'outputs/T07b',T07B)
    receipts['T07b']=T07B
    c=yaml.safe_load((root/'configs/t04_models.yaml').read_text(encoding='utf-8-sig'))
    require(c['project_id']==PROJECT and c['task_id']=='T04' and c['threshold_status']=='locked' and c['m3_batch_size']==64,'MODEL_CONFIG')
    return receipts


def georgia_stem(raw,r):
    rid=r['record_id']; folder=r['source_folder']
    require(re.fullmatch(r'georgia:[A-Za-z0-9_-]+',rid),'BAD_GEORGIA_ID')
    require(re.fullmatch(r'training/georgia(?:/g[0-9]+)?',folder),'GEORGIA_SOURCE_FOLDER_INVALID '+repr(folder))
    base=(raw/'CinC2021_v1.0.3/training/georgia').resolve()
    require(base.is_relative_to(raw.resolve()),'RAW_PATH_ESCAPE')
    stem=(raw/'CinC2021_v1.0.3'/folder/rid.split(':',1)[1]).resolve()
    require(stem.is_relative_to(base),'RAW_PATH_ESCAPE')
    for ext in ('.hea','.mat'):
        f=stem.with_suffix(ext)
        require(f.resolve().is_relative_to(base) and f.is_file(),'GEORGIA_SOURCE_MISSING_OR_ESCAPE '+str(f))
    return stem


def waveform(r,ds,raw,allowed,forbidden):
    scope_guard(r,allowed,forbidden)
    rid=r['record_id']
    if ds=='SPH':
        require(re.fullmatch(r'A\d{5}',rid),'BAD_SPH_ID')
        p=raw/'SPH_figshare_5779802_v1/extracted_records'/(rid+'.h5'); require(p.resolve().is_relative_to(raw.resolve()),'RAW_PATH_ESCAPE')
        x,info=read_ecg(p); require(raw_array_hash(x)==r['raw_hash'],'SPH_RAW_HASH_MISMATCH')
        x=float32_first(x)
        if info['lead_names']: require(checked_lead_order(info['lead_names'])==list(range(12)),'SPH_DESCRIPTOR_LEAD_CONFLICT')
        require(not info['unit_verbatim'] or info['unit_verbatim'].strip().lower()=='mv','SPH_UNIT_CONFLICT')
    else:
        import wfdb
        stem=georgia_stem(raw,r)
        rec=wfdb.rdrecord(str(stem),physical=False)
        require(float(rec.fs)==500,'NON500_FS_RUNTIME')
        require(canonical_digital_hash(rec.d_signal)==r['signal_sha256'],'GEORGIA_RAW_HASH_MISMATCH')
        idx=checked_lead_order(rec.sig_name); gains=float32_first(np.asarray(rec.adc_gain)[idx])
        require(np.isfinite(gains).all() and np.all(gains!=0),'GEORGIA_GAIN_INVALID')
        # WFDB converts invalid digital sentinels to NaN; use its physical conversion, then cast before QC/processing.
        physical=wfdb.rdrecord(str(stem),physical=True,sampto=5000,return_res=32)
        x=float32_first(physical.p_signal[:,idx]); units=[str(physical.units[j]).strip().lower().replace('μ','u').replace('µ','u') for j in idx]
        factors={'mv':1.,'uv':0.001,'v':1000.}; require(all(u in factors for u in units),'GEORGIA_UNKNOWN_UNIT'); x*=float32_first([factors[u] for u in units])
    require(x.ndim==2 and x.shape[1]==12 and x.shape[0]>=5000,'RUNTIME_SHAPE')
    return x[:5000].copy()


def infer(root,raw,ds,rows,model,device,scaler,logistics):
    import torch
    from scipy.special import expit
    cal=[r for r in rows if r['split']=='calibration']; allowed={r['record_id'] for r in cal}; forbidden={r['record_id'] for r in rows if r['split']=='test'}
    require(not allowed&forbidden,'PARTITION_OVERLAP'); pred=[]; qrows=[]
    print(f'T08_{ds}_CAL_ALLOWED={len(allowed)} TEST_SKIPPED={len(forbidden)} TEST_OPENED=NO',flush=True)
    for i in range(0,len(cal),64):
        batch=cal[i:i+64]; features=[]; tensors=[]
        for r in batch:
            scope_guard(r,allowed,forbidden)
            try: x=waveform(r,ds,raw,allowed,forbidden)
            except Exception:
                print(f'T08_{ds}_CAL_READ_FAILURE record_id={r["record_id"]} completed={len(qrows)} unreadable_observed=1 TEST_OPENED=NO',flush=True); raise
            q=qc(x); f=rr_features(x); features.append(f)
            tensor,affected=apply_scaler(x,scaler['mean'],scaler['sd']); tensors.append(tensor)
            qrows.append(dict(category=r['category'],**q,qrs_fail=f['qrs_fail'],scaled_nonfinite=affected))
        z={}
        for k,m in logistics.items():
            X,_=design_features(features,np.asarray(m['impute_medians']),which=k); z[k]=X@np.asarray(m['coef'])+m['intercept']
        require(all(r['record_id'] in allowed and r['record_id'] not in forbidden for r in batch),'MODEL_BOUNDARY')
        with torch.inference_mode(): logits=model(torch.from_numpy(np.stack(tensors)).to(device)).cpu().numpy()
        for j,r in enumerate(batch):
            p=dict(record_id=r['record_id'],batch_1='NOT_APPLICABLE',category_v2=r['category'])
            for k,v in [('M1_AF',z['M1'][j]),('M2_AF',z['M2'][j]),('M3_AF',logits[j,0]),('M3_AFLT',logits[j,1])]:
                require(np.isfinite(v),'NONFINITE_SCORE'); p[k+'_logit']=f'{float(v):.10f}'; p[k+'_probability']=f'{float(expit(float(v))):.10f}'
            pred.append(p)
        if i%1024==0: print(f'T08_{ds}_CAL_PROGRESS={min(i+64,len(cal))}/{len(cal)}',flush=True)
    score_ids(pred,allowed,forbidden)
    print(f'T08_{ds}_TEST_OPENED=NO TEST_SKIPPED={len(forbidden)} CAL_READABLE={len(pred)} CAL_UNREADABLE=0',flush=True)
    return pred,qrows

