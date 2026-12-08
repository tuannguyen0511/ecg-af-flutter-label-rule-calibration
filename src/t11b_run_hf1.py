import argparse,csv,hashlib,json,math,os,re,sys,time,traceback
from pathlib import Path
from collections import Counter
from t11b_pool_hf1 import deterministic_pooling, summed_bce, require_strict, cuda_pool_smoke
import numpy as np
SEED=20261120
PIN='78eb3227f682bc6ddb8545d4d8431e50c34c6e97baede64bf420079b4d0c5158'
def req(v,m):
    if not v: raise RuntimeError('T11B_'+m)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p,cols):
    req(p.is_file(),'MISSING '+str(p))
    with p.open(encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f);req(set(cols.split())<=set(r.fieldnames or []),'SCHEMA '+str(p)+' '+str(r.fieldnames));rows=list(r)
    print('T11B_INPUT',p,len(rows),r.fieldnames,flush=True);return rows
def unique(rows,key='record_id'):
    d={r[key]:r for r in rows};req(len(d)==len(rows) and '' not in d,'DUPLICATE_ID '+key);return d
def safe(base,rel):
    p=(base/rel).resolve();req(p.is_relative_to(base.resolve()),'PATH_ESCAPE '+str(p));return p
def manifest(folder,pin=None):
    p=folder/'MANIFEST.sha256';h=sha(p);req(pin is None or h==pin,'MANIFEST_PIN '+str(p));seen=set()
    for line in p.read_text(encoding='utf-8-sig').splitlines():
        m=re.fullmatch(r'([a-fA-F0-9]{64})\s+\*?(.+)',line);req(m is not None,'MANIFEST_FORMAT');q=safe(folder,m[2]);req(q not in seen and sha(q)==m[1].lower(),'MANIFEST_ENTRY '+str(q));seen.add(q)
    req(bool(seen),'EMPTY_MANIFEST');print('T11B_MANIFEST_PASS',folder,h,flush=True);return h
def split(rows):
    out=[]
    for a in (0,1):
        rs=sorted((r for r in rows if int(r['af'])==a),key=lambda r:hashlib.sha256(('A03-A8-CPSC-v1'+r['record_id']).encode()).hexdigest());n=len(rs)
        for i,r in enumerate(rs):out.append(dict(r,split='train' if i<math.floor(.8*n) else 'val' if i<math.floor(.8*n)+math.floor(.1*n) else 'internal_test'))
    req(len(out)==len(rows),'SPLIT_COVERAGE');return sorted(out,key=lambda r:r['record_id'])
def scope(r,allowed,forbidden):
    req(r['record_id'] in allowed and r['record_id'] not in forbidden and r['split'] in ('train','val','calibration'),'TEST_OR_UNAUTHORIZED_BLOCKED')
def scaler(rows,reader):
    n=np.zeros(12,np.int64);s=np.zeros(12);ss=np.zeros(12)
    for r in rows:
        req(r['split']=='train','SCALER_NONTRAIN');x=np.asarray(reader(r),dtype=np.float32);x=np.where(np.isfinite(x),x,np.float32(np.nan));x=x-np.nanmedian(x,axis=0);ok=np.isfinite(x);v=np.where(ok,x,0).astype(np.float64);n+=ok.sum(0);s+=v.sum(0);ss+=(v*v).sum(0)
    req(np.all(n>0),'SCALER_EMPTY_LEAD');mean=s/n;sd=np.sqrt(np.maximum(ss/n-mean**2,0));req(np.all(sd>0),'SCALER_ZERO_SD');return dict(mean=mean.tolist(),sd=sd.tolist(),fit_split='train',fit_ids_sha256=hashlib.sha256('\n'.join(r['record_id'] for r in rows).encode()).hexdigest(),n_records=len(rows))
def write_csv(p,rows):
    req(bool(rows),'EMPTY_OUTPUT '+str(p));tmp=p.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    os.replace(tmp,p)
def dump(p,obj):p.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n',encoding='utf-8')
def stem_for(raw,r,ds):
    if ds=='LSAS':base=raw/'LSAS-ECG_ecg-arrhythmia_v1.0.0';rel=r['record_id'];ext='.mat'
    elif ds=='MIMIC':base=raw/'MIMIC_IV_ECG_v1.0';rel=r['waveform_path'];ext='.dat'
    else:
        base=raw/'CinC2021_v1.0.3';folder=r['source_folder'];rid=r['record_id'].split(':')[-1];req(re.fullmatch(r'[A-Za-z0-9_-]+',rid) is not None,'BAD_CINC_ID');req(re.fullmatch(r'training/(?:cpsc_2018(?:_extra)?|georgia)(?:/[A-Za-z0-9_-]+)*',folder) is not None,'BAD_SOURCE_FOLDER '+folder);rel=folder+'/'+rid;ext='.mat'
    p=safe(base,rel)
    for e in ('.hea',ext):req(safe(base,rel+e).is_file(),'MISSING_WAVEFORM '+str(p)+e)
    return p,ext

def physical(raw,r,ds,t08,allowed,forbidden):
    import wfdb
    scope(r,allowed,forbidden)
    if ds in ('SPH','GEORGIA'):return t08.waveform(r,ds,raw,allowed,forbidden)
    p,ext=stem_for(raw,r,ds);h=wfdb.rdheader(str(p));req(all(z==p.name+ext for z in h.file_name),'HEADER_PATH '+str(p));req(h.fs==500 and h.n_sig==12 and h.sig_len>=5000,'HEADER_SHAPE '+str(p));idx=t08.checked_lead_order(h.sig_name);req(np.isfinite(h.adc_gain).all() and np.all(np.asarray(h.adc_gain)!=0),'GAIN')
    if ds=='CPSC':
        d=wfdb.rdrecord(str(p),physical=False);req(t08.canonical_digital_hash(d.d_signal)==r['signal_sha256'],'CPSC_DIGITAL_HASH '+r['record_id'])
    x=wfdb.rdrecord(str(p),physical=True,sampto=5000,return_res=32);a=np.asarray(x.p_signal[:,idx],np.float32);units=[str(x.units[j]).strip().lower().replace('μ','u').replace('µ','u') for j in idx];f={'mv':1.,'uv':.001,'v':1000.};req(all(u in f for u in units),'UNIT');a*=np.asarray([f[u] for u in units],np.float32);req(a.shape==(5000,12),'SHAPE');return a

def run(root):
    import torch,yaml
    from sklearn.metrics import average_precision_score,roc_curve
    import t08_extension as t08
    from t04_model import seed_all,import_upstream_xresnet
    from t04_signal import apply_scaler
    out=root/'outputs/T11B';md=root/'models/T11B';raw=(root.parent/'Shared_Data/raw').resolve();req(raw.is_dir(),'RAW_MISSING')
    cfg=yaml.safe_load((root/'configs/t11b.yaml').read_text());req(cfg=={'seed':SEED,'internal_test_open':False,'batch_size':64,'lr':[.001,.0003],'epochs':40,'patience':5},'CONFIG_DRIFT')
    old=yaml.safe_load((root/'configs/t04_models.yaml').read_text(encoding='utf-8-sig'));req(old['project_id']=='NCHU_5090_A03' and old['m3_batch_size']==64 and old['m3_loss']=='BCEWithLogitsLoss_summed_across_two_labels' and old['m3_lr_grid']==cfg['lr'] and old['m3_epochs_max']==cfg['epochs'] and old['m3_patience']==cfg['patience'] and old['m3_optimizer']=='Adam' and old['seed']==SEED,'T04_CONFIG');print('T11B_T04_CONFIG',json.dumps(old,default=str),flush=True)
    req((root/'src/t04_xresnet1d.py').is_file(),'ARCH_MISSING');req(torch.cuda.is_available(),'CUDA_MISSING');print('T11B_GPU',torch.cuda.get_device_name(),flush=True)
    receipts=t08.gate(root,yaml.safe_load((root/'configs/t08_extension.yaml').read_text()));receipts['T08']=manifest(root/'outputs/T08','e487cbd3616b2b5c5892bfb6481790cd817986780355cb4470dd3d429f763a97')
    bad=set()
    for p in ('outputs/T07/exact_duplicate_groups.csv','outputs/T07b/duplicate_exact_groups.csv'):
        for r in read(root/p,'dataset record_id group_size'):
            req(int(r['group_size'])>=2,'DUP_GROUP');bad.add(r['record_id'])
    initial=[]
    for tag in ('cpsc_2018','cpsc_2018_extra'):
        initial+=read(root/f'outputs/T07/labels_cinc_{tag}.csv','dataset record_id patient_id category af afl unreadable age age_group sex fs_hz duration_s n_leads source_folder signal_sha256')
    unique(initial);eligible=[];flow=[]
    for r in initial:
        reason='eligible'
        if r['unreadable']!='0' or not r['signal_sha256']:reason='unreadable'
        elif float(r['fs_hz'])!=500 or float(r['n_leads'])!=12 or float(r['duration_s'])<10:reason='signal_geometry'
        elif r['age_group']!='age_ge_18':reason='age'
        elif r['record_id'] in bad:reason='duplicate'
        if reason=='eligible':
            req(float(r['age'])>=18 and r['af'] in ('0','1') and r['afl'] in ('0','1'),'LABEL_OR_AGE');eligible.append(r)
        flow.append(dict(record_id=r['record_id'],reason=reason))
    rs=split(eligible);train=[r for r in rs if r['split']=='train'];val=[r for r in rs if r['split']=='val'];forbid={r['record_id'] for r in rs if r['split']=='internal_test'};allowed={r['record_id'] for r in train+val}
    req(train and val and forbid and not allowed&forbid,'SOURCE_SPLIT');print('T11B_CPSC_COUNTS',len(initial),len(rs),sum(int(r['af']) for r in rs),len(train),len(val),len(forbid),flush=True)
    print('T11B_HF1_ELIGIBILITY_FLOW',json.dumps(dict(Counter(r['reason'] for r in flow)),sort_keys=True),flush=True)
    print('T11B_HF1_ELIGIBLE_ACTUAL N='+str(len(rs))+' AF='+str(sum(int(r['af']) for r in rs))+' EXPECTED_APPROX_N=9489 EXPECTED_APPROX_AF=1168 NO_ADJUSTMENT=YES',flush=True)
    targets={}; metadata,_=t08.load_metadata(root,raw)
    for ds in ('LSAS','SPH','GEORGIA','MIMIC'):
        if ds=='LSAS':
            rr=read(root/'outputs/T04/a4_split_manifest.csv','record_id set_type batch_1 batch_2 category_v2 age sex af_rule_AF af_rule_AFAFL split_a4');rr=[dict(r,split=r['split_a4'],category=r['category_v2']) for r in rr]
        elif ds=='MIMIC':
            p=root/'outputs/T11A/split_mimic.csv'
            if not p.exists():print('MIMIC_SKIPPED_PENDING_T11A',flush=True);continue
            receipts['T11A']=manifest(p.parent,PIN);rr=read(p,'subject_id study_id waveform_path category y_AF y_ALL split');req(len(rr)==161270,'MIMIC_N');rr=[dict(r,record_id=r['subject_id']) for r in rr]
        else:
            rr=read(root/f'outputs/T08/split_{ds.lower()}.csv','record_id patient_id age sex category y_AF y_ALL afl split');mm=unique(metadata[ds]);rr=[{**mm[r['record_id']],**r} for r in rr]
        unique(rr);cal=[r for r in rr if r['split']=='calibration'];ft={r['record_id'] for r in rr if r['split']!='calibration'};al={r['record_id'] for r in cal};req(cal and not al&ft,'TARGET_SCOPE');req(ds!='MIMIC' or (len(cal)==80634 and len(ft)==80636),'MIMIC_SPLIT');targets[ds]=(cal,al,ft);print('T11B_TARGET',ds,len(cal),len(ft),flush=True)
    # Check only authorized waveform paths, not held-out paths or headers.
    for r in train+val:stem_for(raw,r,'CPSC')
    for ds,(cal,al,ft) in targets.items():
        for r in cal:
            if ds=='SPH':req(safe(raw,'SPH_figshare_5779802_v1/extracted_records/'+r['record_id']+'.h5').is_file(),'SPH_PATH')
            else:stem_for(raw,r,ds)
    seed_all(SEED);torch.use_deterministic_algorithms(True);torch.backends.cudnn.allow_tf32=False
    def model_new():
        m=import_upstream_xresnet(root/'cache/T04/upstream/ecg_ptbxl_benchmarking');req(sum(p.numel() for p in m.parameters())==1806722,'PARAMETER_COUNT');return m.to('cuda')
    cuda_pool_smoke()
    m=model_new();m.train();require_strict()
    with deterministic_pooling():
        z=m(torch.randn(2,12,5000,device='cuda'));loss=summed_bce(z,torch.zeros_like(z));loss.backward()
    req(all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in m.parameters() if p.requires_grad),'MODEL_SMOKE_GRADIENT')
    del z,loss,m;torch.cuda.synchronize();seed_all(SEED);torch.use_deterministic_algorithms(True);require_strict()
    print('T11B_HF1_MODEL_BACKWARD_PASS=YES PARAMS=1806722 STRICT_DETERMINISM=YES',flush=True)
    print('T11B_PREFLIGHT_PASS PARAMS=1806722 TEST_OPENED=NO',flush=True)
    prepare_restart(root)
    write_csv(out/'eligibility.csv',flow);write_csv(out/'split_cpsc.csv',[{k:r[k] for k in ('record_id','af','afl','split')} for r in rs]);dump(out/'frozen_receipts.json',receipts)
    reader=lambda r:physical(raw,r,'CPSC',t08,allowed,forbid)
    # Cache only authorized source data, on CPU; no internal test waveform read.
    cache={r['record_id']:reader(r) for r in train+val};sc=scaler(train,lambda r:cache[r['record_id']]);dump(md/'cpsc_scaler.json',sc)
    for folder,names in ((out,('eligibility.csv','split_cpsc.csv','frozen_receipts.json')),(md,('cpsc_scaler.json',))):
        for name in names:req(sha(folder/name)==sha(folder/'_superseded_hf0'/name),'HF0_REPRODUCTION_MISMATCH '+name)
    print('T11B_HF1_PARTIAL_REPRODUCED=4/4',flush=True)
    def tensor(x):
        z,_=apply_scaler(x,sc['mean'],sc['sd']);req(z.shape==(12,5000) and z.dtype==np.float32 and np.isfinite(z).all(),'SCALED_TENSOR');return z
    def arrays(rr):return np.stack([tensor(cache[r['record_id']]) for r in rr]),np.asarray([[int(r['af']),int(r['afl'])] for r in rr],np.float32)
    X,Y=arrays(train);V,W=arrays(val);del cache
    def predict(m,x):
        m.eval();result=[]
        with torch.inference_mode():
            for i in range(0,len(x),64):result.append(m(torch.from_numpy(x[i:i+64]).to('cuda')).cpu().numpy())
        z=np.concatenate(result);req(z.shape==(len(x),2) and np.isfinite(z).all(),'PREDICTION_SHAPE');return z
    start=time.perf_counter();torch.cuda.reset_peak_memory_stats();best=None;history=[]
    for lr in cfg['lr']:
        seed_all(SEED);torch.use_deterministic_algorithms(True);require_strict();m=model_new();opt=torch.optim.Adam(m.parameters(),lr=lr);rng=np.random.default_rng(SEED);top=-1.;stale=0;state=None
        for epoch in range(1,41):
            m.train();losses=[];order=rng.permutation(len(X))
            for i in range(0,len(X),64):
                ix=order[i:i+64];opt.zero_grad(set_to_none=True);require_strict()
                with deterministic_pooling():
                    z=m(torch.from_numpy(X[ix]).to('cuda'));loss=summed_bce(z,torch.from_numpy(Y[ix]).to('cuda'));req(torch.isfinite(loss).item(),'LOSS_NONFINITE');loss.backward()
                opt.step();losses.append(float(loss.detach()))
            pred=predict(m,V);ap=float(average_precision_score(W[:,0],pred[:,0]));history.append(dict(lr=lr,epoch=epoch,train_loss=float(np.mean(losses)),val_auprc=ap));print('T11B_EPOCH',history[-1],flush=True)
            if ap>top:top=ap;stale=0;state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()};be=epoch
            else:stale+=1
            if stale>=5:break
        req(state is not None,'NO_BEST_STATE')
        if best is None or top>best[0]:best=(top,lr,be,state)
        del m,opt
    elapsed=time.perf_counter()-start;peak=torch.cuda.max_memory_allocated();m=model_new();m.load_state_dict(best[3],strict=True);z=predict(m,V)[:,0];fpr,tpr,th=roc_curve(W[:,0],z);ix=np.flatnonzero(np.isfinite(th));req(len(ix)>0,'YOUDEN');threshold=float(th[ix[np.argmax((tpr-fpr)[ix])]]);torch.save(best[3],md/'m3cpsc.pt');write_csv(out/'training_history.csv',history)
    card=dict(hotfix='HF1',deterministic_algorithms='strict',adaptive_max_pool_training='CPU_autograd_only',loss_reduction='sum_of_two_label_means',eligibility_flow=dict(Counter(r['reason'] for r in flow)),eligible_n=len(rs),eligible_af=sum(int(r['af']) for r in rs),val_auprc=best[0],lr=best[1],epoch=best[2],threshold_logit=threshold,internal_test='SEALED_USER_OVERRIDE',training_runtime_s=elapsed,peak_vram_bytes=peak,weights_sha256=sha(md/'m3cpsc.pt'),train_n=len(train),val_n=len(val),internal_test_n=len(forbid));dump(md/'model_card.json',card)
    del X,Y,V,W
    from scipy.special import expit
    for ds,(cal,al,ft) in targets.items():
        scores=[]
        for i in range(0,len(cal),64):
            batch=cal[i:i+64];x=np.stack([tensor(physical(raw,r,ds,t08,al,ft)) for r in batch]);z=predict(m,x)[:,0]
            for r,v in zip(batch,z):scores.append(dict(record_id=r['record_id'],category_v2=r['category'],M3CPSC_AF_logit=f'{float(v):.10f}',M3CPSC_AF_probability=f'{float(expit(float(v))):.10f}'))
            if i%1024==0:print('T11B_CAL_PROGRESS',ds,min(i+64,len(cal)),len(cal),flush=True)
        ids=set(unique(scores));req(ids==al and not ids&ft,'SCORE_SCOPE');write_csv(out/f'scores_{ds.lower()}_calibration_m3cpsc.csv',scores)
    t08.gate(root,yaml.safe_load((root/'configs/t08_extension.yaml').read_text()))
    if 'T11A' in receipts:manifest(root/'outputs/T11A',PIN)
    manifest(root/'outputs/T08',receipts['T08'])
    for task,h in receipts.items():
        # T08 gate returns manifest hashes; verify explicitly known manifests again.
        p=root/'outputs'/task/'MANIFEST.sha256'
        if p.is_file() and isinstance(h,str) and re.fullmatch(r'[a-f0-9]{64}',h):req(sha(p)==h,'FROZEN_DRIFT '+task)
    for folder in (md,out):
        files=sorted(p for p in folder.rglob('*') if p.is_file() and p.name!='MANIFEST.sha256');(folder/'MANIFEST.sha256').write_text(''.join(f'{sha(p)}  {p.relative_to(folder).as_posix()}\n' for p in files),encoding='utf-8')
    report=root/'reports/NCHU_5090_A03-T11B_REPORT.md';req(not report.exists(),'REPORT_EXISTS');report.parent.mkdir(parents=True,exist_ok=True);report.write_text('# T11B HF1 calibration-only execution\n\n'+json.dumps(card,indent=2)+'\n\nHF1 routes gradient-bearing adaptive max pooling to CPU and retains strict deterministic algorithms. BCE sums two per-label batch means per T04 config. Earlier failed-run artifacts retained in _superseded_hf0. Internal test metrics deferred by explicit user instruction. Target test waveforms not read.\n',encoding='utf-8');print(f'T11B_PASS SCOPE=CALIBRATION_ONLY ORDER_COMPLETE=NO INTERNAL_TEST_DEFERRED=YES TEST_OPENED=NO TRAINING_RUNTIME_S={elapsed:.3f} PEAK_VRAM_BYTES={peak}',flush=True)

def prepare_restart(root):
    out=root/'outputs/T11B';md=root/'models/T11B'
    report=root/'reports/NCHU_5090_A03-T11B_REPORT.md'
    req(not report.exists(),'REPORT_EXISTS_STOP')
    expected={out:{'eligibility.csv','split_cpsc.csv','frozen_receipts.json'},md:{'cpsc_scaler.json'}}
    # Validate both directories before moving anything. Refuse any unexpected file.
    for folder,names in expected.items():
        req(folder.is_dir() and not folder.is_symlink() and folder.resolve().is_relative_to(root.resolve()),'HF0_DIRECTORY_MISSING '+str(folder))
        req({p.name for p in folder.iterdir()}==names,'HF0_OUTPUT_LAYOUT_UNEXPECTED '+str(folder))
        for name in names:
            p=folder/name;req(p.is_file() and not p.is_symlink(),'HF0_OUTPUT_INVALID '+str(p))
    for folder,names in expected.items():
        archive=folder/'_superseded_hf0';archive.mkdir()
        for name in sorted(names):
            p=folder/name;h=sha(p);p.rename(archive/name);req(sha(archive/name)==h,'HF0_ARCHIVE_HASH');print('T11B_HF0_ARCHIVED',str(archive/name),h,flush=True)
    print('T11B_HF1_RESTART_READY=YES HF0_PARTIAL_FILES_PRESERVED=4',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',required=True);a=p.parse_args();root=Path(a.project_root).resolve();req(root.name=='NCHU_5090_A03','ROOT')
    try:run(root)
    except Exception:traceback.print_exc();print('T11B_FAIL TEST_OPENED=NO PARTIAL_OUTPUT_PRESERVED=YES',flush=True);sys.exit(2)
