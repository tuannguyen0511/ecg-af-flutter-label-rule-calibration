"""A03 T08: metadata-first extension lock; calibration-only waveform access."""
import argparse, collections, hashlib, json, math, os, re, sys, traceback
from pathlib import Path
import numpy as np
import yaml
from t07b_common import (sha_file, verify_manifest, frozen_manifest_gate, csv_rows, csv_blob, json_blob, write_immutable, raw_array_hash, canonical_digital_hash, LEADS)
from t04_common import checked_lead_order, pnull
from t04_signal import rr_features, apply_scaler
from t04_model import seed_all, design_features, import_upstream_xresnet
from t07b_sph import read_ecg
from t07_labels import label_sph

PROJECT='NCHU_5090_A03'
A6='02ff6b4a9748a51c33c67c27d50bcdfda5efbd14e88bcf37e70c62bdd7df60f7'
T07B='8bbba3c5b8be9c5dab78ab247110a971839529e4164549f9503bdf3e9e1c154d'
CATS=('AF_only','AFL_only','both','neither')
SCORE_FIELDS=['record_id','batch_1','category_v2','M1_AF_logit','M1_AF_probability','M2_AF_logit','M2_AF_probability','M3_AF_logit','M3_AF_probability','M3_AFLT_logit','M3_AFLT_probability']

def require(ok,msg):
    if not ok: raise RuntimeError('T08_'+msg)

def unique(rows,key='record_id'):
    d={r[key]:r for r in rows}; require(len(d)==len(rows) and '' not in d,'NONUNIQUE_OR_EMPTY_ID'); return d

def read(root,rel): return list(csv_rows(root/rel))
def category(a,b): return 'both' if a and b else 'AF_only' if a else 'AFL_only' if b else 'neither'
def counts(rs):
    return dict(N=len(rs), AF=sum(r['y_AF'] for r in rs), AFL=sum(r['afl'] for r in rs), both=sum(r['y_AF'] and r['afl'] for r in rs), **{c:sum(r['category']==c for r in rs) for c in CATS if c!='both'})

def eligible(rows,ds,duplicates):
    unique(rows); flow=[]
    def step(rule,keep):
        nonlocal rows
        old=len(rows); rows=[r for r in rows if keep(r)]; c=counts(rows)
        require(c['AF_only']+c['AFL_only']+c['both']+c['neither']==len(rows),'CATEGORY_SUM')
        flow.append(dict(rule=rule,n_removed=old-len(rows),n_remaining=len(rows),AF=c['AF'],AFL=c['AFL'],both=c['both']))
    for r in rows:
        if r['fs_hz']!='': require(float(r['fs_hz'])==500,'NON500_FS '+ds+' '+r['record_id'])
        elif r['readable']: raise RuntimeError('T08_READABLE_FS_MISSING')
    step('initial',lambda r:True)
    step('readable_12lead_500Hz_native_ge10s',lambda r:r['readable'] and float(r['n_leads'])==12 and float(r['duration_s'])>=10)
    step('age_ge18',lambda r:r['age_group']=='age_ge_18')
    step('exclude_all_exact_duplicate_members',lambda r:r['record_id'] not in duplicates)
    if ds=='SPH':
        require(all(r['patient_id'].strip() for r in rows),'MISSING_SPH_PATIENT_ID')
        first={}
        for r in sorted(rows,key=lambda r:r['record_id']): first.setdefault(r['patient_id'],r['record_id'])
        step('smallest_record_id_per_patient',lambda r:first[r['patient_id']]==r['record_id'])
    else: step('record_level',lambda r:True)
    require(all(r['label_valid'] for r in rows),'ELIGIBLE_INVALID_LABEL')
    require(sum(r['n_removed'] for r in flow)+len(rows)==flow[0]['n_remaining'],'FLOW_SUM')
    return sorted(rows,key=lambda r:r['record_id']),flow

def split_rows(rows,ds):
    salt='A03-EXT-'+ds+'-v1'; result=[]
    for cat in CATS:
        sub=sorted((r for r in rows if r['category']==cat),key=lambda r:(hashlib.sha256((salt+r['record_id']).encode()).hexdigest(),r['record_id']))
        for i,r in enumerate(sub): result.append(dict(r,split='calibration' if i<len(sub)//2 else 'test'))
    require(len(result)==len(rows),'SPLIT_COVERAGE'); return sorted(result,key=lambda r:r['record_id'])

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

def snapshot(root):
    result={}
    for sub in ('src','tests','configs','plan'):
        for p in (root/sub).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and not re.match(r'^(?:test_)?t08_',p.name):
                require(not p.is_symlink(),'FROZEN_SYMLINK'); result[p.relative_to(root).as_posix()]=sha_file(p)
    return result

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

def load_metadata(root,raw):
    source=json.loads((root/'outputs/T07/source_discovery.json').read_text(encoding='utf-8'))
    checks=unique(read(root,'outputs/T07/download_checksums.csv'),'rel')
    def safe(rel):
        p=(raw/rel).resolve(); require(p.is_relative_to(raw.resolve()),'RAW_PATH_ESCAPE'); return p
    files=[f for f in source['SPH']['files'] if f['name']=='metadata.csv']; require(len(files)==1,'SPH_METADATA_SOURCE')
    rel=files[0]['rel']; meta=safe(rel); require(sha_file(meta)==checks[rel]['sha256'],'SPH_METADATA_HASH')
    sm=unique(list(csv_rows(meta)),'ECG_ID'); sl=unique(read(root,'outputs/T07/labels_sph.csv')); sq=unique(read(root,'outputs/T07b/sph_signal_qc.csv'))
    require(set(sm)==set(sl)==set(sq) and len(sm)==25770,'SPH_ID_SET')
    out={'SPH':[],'GEORGIA':[]}
    for rid,r in sl.items():
        q=sq[rid]; m=sm[rid]; a,b,valid=label_sph(m['AHA_Code']); require((int(a),int(b))==(int(r['af']),int(r['afl'])),'SPH_LABEL_MISMATCH')
        require(str(m['Patient_ID']).strip()==r['patient_id'].strip(),'SPH_PATIENT_ID_MISMATCH')
        out['SPH'].append(dict(r,fs_hz=q['fs_hz'],n_leads=q['n_leads'],duration_s=q['duration_s'],readable=q['qc_status']=='OK',label_valid=valid,y_AF=int(a),afl=int(b),y_ALL=int(a or b),category=category(a,b),raw_hash=q['sha256_raw_array_v1']))
    for r in read(root,'outputs/T07/labels_cinc_georgia.csv'):
        require(r['dataset']=='CinC_georgia','GEORGIA_DATASET_MISMATCH'); a,b=int(r['af']),int(r['afl']); require(a in (0,1) and b in (0,1),'INVALID_LABEL')
        # T07 hash proves waveform readable independently of label validity.
        out['GEORGIA'].append(dict(r,readable=bool(r['signal_sha256']),label_valid=r['unreadable']=='0',y_AF=a,afl=b,y_ALL=int(a or b),category=category(a,b)))
    bad=collections.defaultdict(set)
    for rel in ('outputs/T07/exact_duplicate_groups.csv','outputs/T07b/duplicate_exact_groups.csv'):
        for r in read(root,rel):
            require(int(r['group_size'])>=2,'INVALID_DUPLICATE_GROUP')
            if r['dataset'] in ('SPH','CinC_georgia'): bad['SPH' if r['dataset']=='SPH' else 'GEORGIA'].add(r['record_id'])
    return out,bad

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

def run(root,fresh):
    import torch
    root=Path(root).resolve(); cfg=yaml.safe_load((root/'configs/t08_extension.yaml').read_text()); require(cfg['project_id']==PROJECT and cfg['task_id']=='T08','CONFIG_CONTEXT')
    print('PROJECT_ID=NCHU_5090_A03 TASK_ID=T08 MODE='+('FRESH' if fresh else 'RUN'),flush=True)
    receipts=gate(root,cfg); before=snapshot(root); raw=(root.parent/'Shared_Data/raw').resolve(); require(raw.is_dir(),'RAW_MISSING')
    data,bad=load_metadata(root,raw); blobs={}; splits={}; status=[]
    def emit(name,rows,cols=None): blobs[name]=csv_blob(cols or list(rows[0]),rows)
    for ds in ('SPH','GEORGIA'):
        tag=ds.lower(); initial=data[ds]; eligible_rows,flow=eligible(initial,ds,bad[ds]); rs=split_rows(eligible_rows,ds); splits[ds]=rs
        emit('flow_'+tag+'.csv',flow)
        emit('split_'+tag+'.csv',rs,['record_id','patient_id','age','sex','category','y_AF','y_ALL','afl','split'])
        subsets=[('full',rs)]+[(s,[r for r in rs if r['split']==s]) for s in ('calibration','test')]
        gate_pass=all(sum(r['afl'] for r in sub)>=30 for s,sub in subsets if s!='full')
        emit('split_counts_'+tag+'.csv',[dict(subset=s,**counts(sub),AFL_gate='PASS' if gate_pass else 'FAIL_DESCRIPTIVE_ONLY') for s,sub in subsets])
        emit('p_null_'+tag+'.csv',[dict(subset=s,**pnull([dict(af_rule_AF=r['y_AF'],af_rule_AFAFL=r['y_ALL']) for r in sub])) for s,sub in subsets])
        status.append(dict(cohort=ds,metadata_readable=sum(r['readable'] for r in initial),metadata_unreadable=sum(not r['readable'] for r in initial),eligible=len(rs),AFL_gate='PASS' if gate_pass else 'FAIL_DESCRIPTIVE_ONLY',test_skipped=sum(r['split']=='test' for r in rs)))
    print('T08_METADATA_STATUS='+json.dumps(status,sort_keys=True),flush=True)
    for r in splits['GEORGIA']:
        if r['split']=='calibration': georgia_stem(raw,r)
    print('T08_GEORGIA_CAL_PATH_PREFLIGHT_PASS',flush=True)
    # Both splits are fixed in memory before model construction or waveform access.
    require(torch.cuda.is_available(),'CUDA_NOT_AVAILABLE'); seed_all(20261120); device='cuda'; torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32=False
    folder=root/'models/T04'; scaler=json.loads((folder/'fold18_scaler.json').read_text()); require(scaler['fit_folds']==list(range(1,9)),'SCALER_FOLDS'); require(np.isfinite(scaler['mean']).all() and np.isfinite(scaler['sd']).all() and min(scaler['sd'])>0,'SCALER_VALUES')
    model=import_upstream_xresnet(root/'cache/T04/upstream/ecg_ptbxl_benchmarking'); model.load_state_dict(torch.load(folder/'m3.pt',map_location='cpu',weights_only=True),strict=True); model.to(device).eval()
    logistics={k:json.loads((folder/(k.lower()+'.json')).read_text()) for k in ('M1','M2')}
    for ds,rs in splits.items():
        tag=ds.lower(); pred,qrs=infer(root,raw,ds,rs,model,device,scaler,logistics); emit('scores_'+tag+'_calibration.csv',pred,SCORE_FIELDS)
        summary=[]; desc=[]
        for cat in CATS:
            qq=[q for q in qrs if q['category']==cat]; vals=[float(p['M3_AF_logit']) for p in pred if p['category_v2']==cat]
            summary.append(dict(category=cat,N=len(qq),**{k:sum(q[k] for q in qq) for k in ('nan','flat','clipping','nonfinite','qrs_fail','scaled_nonfinite')}))
            quart=np.percentile(vals,[25,50,75]) if vals else ['NA']*3
            desc.append(dict(category=cat,N=len(vals),Q1=quart[0],median=quart[1],Q3=quart[2],IQR=float(quart[2]-quart[0]) if vals else 'NA'))
        emit('qc_'+tag+'_calibration.csv',summary); emit('m3_logit_'+tag+'_calibration.csv',desc)
    require(gate(root,cfg)==receipts and snapshot(root)==before,'FROZEN_CHANGED')
    out=root/'outputs/T08'; manifest=''.join(f'{hashlib.sha256(v).hexdigest()}  {k}\n' for k,v in sorted(blobs.items())).encode(); mh=hashlib.sha256(manifest).hexdigest()
    for k,v in sorted(blobs.items()): write_immutable(out/k,v,fresh)
    write_immutable(out/'MANIFEST.sha256',manifest,fresh); verify_manifest(out,mh)
    report=['# EXECUTOR REPORT | NCHU_5090_A03-T08','', 'STATUS: '+json.dumps(status,sort_keys=True)+'; TEST_OPENED=NO; QC_SCOPE=CALIBRATION_ONLY','', 'A6 SHA256: '+A6,'Output manifest SHA256: '+mh,'Frozen receipts: '+json.dumps(receipts,sort_keys=True),'SPH order and mV: A6; Liu et al. DOI 10.1038/s41597-022-01403-5.','QC: first 5000 samples, float32, counts only; RR and scaler reused from T04 (internal float64 promotion preserved after initial cast).','Georgia physical conversion via WFDB; batch_1=NOT_APPLICABLE.','No downloads, MIMIC waveform reads, LSAS analysis, training or threshold changes.','AFL gate failure denotes descriptive-only cohort, not a changed split.','All scored calibration records readable; test readability is historical metadata only.','Frozen unchanged: YES','Calibration scoring readable/unreadable: '+json.dumps({ds:{'readable':sum(r['split']=='calibration' for r in rs),'unreadable':0} for ds,rs in splits.items()},sort_keys=True),'Deliverables:']+['- '+k for k in sorted(blobs)]+['- MANIFEST.sha256','- src/t08_extension.py','- configs/t08_extension.yaml','- tests/test_t08_extension.py','- reports/NCHU_5090_A03-T08_REPORT.md','- logs/NCHU_5090_A03-T08_<timestamp>.log','']
    write_immutable(root/'reports/NCHU_5090_A03-T08_REPORT.md','\n'.join(report).encode(),fresh)
    print('T08_STATUS='+json.dumps(status,sort_keys=True),flush=True); print('T08_MANIFEST_SHA256='+mh,flush=True); print('T08_FROZEN_UNCHANGED=YES TEST_OPENED=NO',flush=True)
    print('T08_FRESH_DETERMINISM_PASS' if fresh else 'T08_RUN_COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--project-root',required=True); p.add_argument('--fresh',action='store_true'); a=p.parse_args()
    try: run(a.project_root,a.fresh)
    except Exception as e: print('T08_TASK_FAIL='+type(e).__name__+': '+str(e),flush=True); traceback.print_exc(); sys.exit(2)
