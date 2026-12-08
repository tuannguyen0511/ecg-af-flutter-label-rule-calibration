"""T04 PTB-XL-only training: M1/M2 logistic, M3 pinned upstream xresnet1d101."""
from __future__ import annotations
import argparse,csv,json,math,os,platform,sqlite3,sys,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from t04_common import *
from t04_signal import load_physical,ptb_raw_stem,rr_features,scaling_batch_stats,apply_scaler,signal_features,summarize_feature_qc
from t04_model import seed_all,design_features,youden_threshold,model_report_metrics,import_upstream_xresnet,auc_metrics

SEED=20261120; FEATURE_COLS=['median_hr','sd_rr','rmssd','cv_rr','qrs_fail','qrs_lead','nonfinite_count','nonfinite_record']

def ptb_records(root,raw):
    base=read_csv(root/'outputs/T03/ptbxl_labels.csv',('ecg_id','patient_id','strat_fold','split_role','y_AF','y_AFAFL','filename_hr'))
    source=read_csv(root/'outputs/T01/ptbxl_labels.csv',('record_id','af_code_present','afl_code_present'))
    a={r['record_id']:r for r in source}
    if len(a)!=len(source) or len(base)!=len(source):raise RuntimeError('PTB_RECORD_JOIN_NOT_ONE_TO_ONE')
    rows=[]
    raw_db=sorted(raw.rglob('ptbxl_database.csv'))
    if len(raw_db)!=1:raise RuntimeError('PTB_SOURCE_DB_NOT_UNIQUE')
    base_raw=raw_db[0].parent
    for r in base:
        rid=r['ecg_id'];s=a.get(rid)
        if s is None:raise RuntimeError('PTB_RECORD_NOT_IN_T01 '+rid)
        af=int(s['af_code_present']);afl=int(s['afl_code_present'])
        if af!=int(r['y_AF']) or int(bool(af or afl))!=int(r['y_AFAFL']):
            raise RuntimeError('PTB_T01_T03_LABEL_MISMATCH '+rid)
        role={'1':'train','2':'train','3':'train','4':'train','5':'train','6':'train','7':'train','8':'train','9':'val','10':'test'}.get(r['strat_fold'])
        if role!=r['split_role']:raise RuntimeError('PTB_FOLD_ROLE_MISMATCH '+rid)
        rel=r['filename_hr'].strip().replace('\\','/')
        if not rel or rel.startswith('/') or ':' in rel or '..' in Path(rel).parts:raise RuntimeError('PTB_BAD_SOURCE_PATH')
        stem=(base_raw/rel).resolve()
        if not stem.is_relative_to(raw.resolve()):raise RuntimeError('PTB_SIGNAL_OUTSIDE_RAW')
        r.update(y_AFLT=afl,category='AF_and_AFL' if af and afl else 'AF_only' if af else 'AFL_only' if afl else 'neither',
                 _stem=str(stem),dataset='ptbxl',record_id=rid,label_group='AF_and_AFL' if af and afl else 'AF_only' if af else 'AFL_only' if afl else 'neither')
        rows.append(r)
    if set(r['record_id'] for r in rows)!=set(a):raise RuntimeError('PTB_T01_T03_ID_SET_DISAGREEMENT')
    patients=defaultdict(set)
    for r in rows:patients[r['patient_id']].add(r['split_role'])
    if any(len(s)>1 for s in patients.values()):raise RuntimeError('PTB_PATIENT_OVERLAP_ACROSS_TRAIN_VAL_TEST')
    return rows

def assert_scaler_train_rows(rows):
    """Explicit leakage assertion before any train-only scaling statistics are read."""
    if not rows or any(r.get('split_role')!='train' or r.get('strat_fold') not in {str(i) for i in range(1,9)} for r in rows):
        raise RuntimeError('SCALER_FOLDS_1_8_ONLY_ASSERT_FAIL')
    return True

def make_feature_cache(path,stamp):
    path.parent.mkdir(parents=True,exist_ok=True)
    con=sqlite3.connect(str(path),timeout=30)
    con.execute('CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY,v TEXT NOT NULL)')
    con.execute('CREATE TABLE IF NOT EXISTS features(dataset TEXT,record_id TEXT,source TEXT, payload TEXT,PRIMARY KEY(dataset,record_id))')
    x=con.execute('SELECT v FROM meta WHERE k="stamp"').fetchone()
    if x and x[0]!=stamp:con.close();raise RuntimeError('FEATURE_CACHE_STAMP_CONFLICT_NO_OVERWRITE')
    if not x:con.execute('INSERT INTO meta(k,v) VALUES ("stamp",?)',(stamp,));con.commit()
    return con

def features_for(rows,con):
    out=[]
    for i,r in enumerate(rows,1):
        old=con.execute('SELECT source,payload FROM features WHERE dataset=? AND record_id=?',(r['dataset'],r['record_id'])).fetchone()
        if old:
            if old[0]!=r['_stem']:raise RuntimeError('FEATURE_CACHE_SOURCE_PATH_CONFLICT')
            feat=json.loads(old[1])
        else:
            feat=signal_features(r['_stem'])
            con.execute('INSERT INTO features VALUES (?,?,?,?)',(r['dataset'],r['record_id'],r['_stem'],json.dumps(feat,sort_keys=True,allow_nan=False,default=str)
                if all(not isinstance(x,float) or math.isfinite(x) for x in feat.values()) else json.dumps({k:(v if not isinstance(v,float) or math.isfinite(v) else None) for k,v in feat.items()},sort_keys=True)))
            if i%100==0:con.commit()
        out.append({**r,**feat})
        if i%1000==0:print('T04_FEATURE_PROGRESS='+str(i)+'/'+str(len(rows)),flush=True)
    con.commit();return out

def scalar_predict(model,data):
    from scipy.special import expit
    return np.asarray(model.decision_function(data),dtype=float)

def fit_logistics(rows,model_dir):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    split={k:[r for r in rows if r['split_role']==k] for k in ('train','val','test')}
    train=split['train'];val=split['val']
    if not train or not val:raise RuntimeError('PTB_TRAIN_OR_VAL_FOLDS_MISSING')
    results={};pred={};model_dir.mkdir(parents=True,exist_ok=True)
    for kind in ('M1','M2'):
        xtr,impute=design_features(train,which=kind)
        xval,_=design_features(val,median=impute,which=kind)
        ytr=np.array([int(r['y_AF']) for r in train]);yval=np.array([int(r['y_AF']) for r in val])
        cs=[1.] if kind=='M1' else [0.01,0.1,1.,10.]
        candidates=[]
        for c in cs:
            model=LogisticRegression(C=c,penalty='l2',max_iter=4000,random_state=SEED,solver='lbfgs')
            model.fit(xtr,ytr)
            z=scalar_predict(model,xval);ap=average_precision_score(yval,z)
            candidates.append((float(ap),c,model,z))
            print(f'T04_{kind}_FOLD9_HPARAM C={c} AUPRC={ap:.12f}',flush=True)
        selected=sorted(candidates,key=lambda x:(-x[0],cs.index(x[1])))[0]
        _,c,model,z=selected
        lock=youden_threshold(yval,z)
        artifact={'model':kind,'feature_order':['median_hr'] if kind=='M1' else ['median_hr','sd_rr','rmssd','cv_rr','qrs_fail'],
                  'impute_medians':[float(x) for x in impute],'coef':[float(x) for x in model.coef_[0]],
                  'intercept':float(model.intercept_[0]),'C':c,'threshold':lock,'train_folds':[1,2,3,4,5,6,7,8],
                  'val_fold':9,'seed':SEED}
        safe_write(model_dir/f'{kind.lower()}.json',(json.dumps(artifact,indent=2,sort_keys=True)+'\n').encode('utf-8'))
        results[kind]=artifact;pred[(kind,'val')]=z
    return results,pred,split

def torch_loader(rows,mu,sd,batch=64,shuffle=False):
    import torch
    from torch.utils.data import Dataset,DataLoader
    class ECG(Dataset):
        def __len__(self):return len(rows)
        def __getitem__(self,i):
            r=rows[i]
            x,affected=apply_scaler(load_physical(r['_stem']),mu,sd)
            labels=np.array([int(r['y_AF']),int(r['y_AFLT'])],dtype=np.float32)
            return torch.from_numpy(x),torch.from_numpy(labels),i
    generator=torch.Generator();generator.manual_seed(SEED)
    return DataLoader(ECG(),batch_size=batch,shuffle=shuffle,num_workers=0,generator=generator,pin_memory=torch.cuda.is_available())

def iterate_epoch(model,loader,optim=None,device='cuda'):
    import torch
    model.train(optim is not None)
    loss_sum=0;n=0;zz=[];yy=[]
    for x,y,_ in loader:
        x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True)
        with torch.set_grad_enabled(optim is not None):
            out=model(x);loss=torch.nn.functional.binary_cross_entropy_with_logits(out,y,reduction='sum')
            if optim is not None:
                optim.zero_grad(set_to_none=True);loss.backward();optim.step()
        loss_sum+=float(loss.item());n+=len(x)
        if optim is None:zz.append(out.detach().cpu().numpy());yy.append(y.cpu().numpy())
    return loss_sum/n,np.concatenate(zz) if zz else None,np.concatenate(yy) if yy else None

def train_m3(rows,model_dir,mu,sd,repo):
    import torch
    from sklearn.metrics import average_precision_score
    if not torch.cuda.is_available():raise RuntimeError('CUDA_REQUIRED_BY_T04_RTX5090')
    print('T04_GPU='+torch.cuda.get_device_name(0)+' torch='+torch.__version__+' cuda='+str(torch.version.cuda),flush=True)
    seed_all(SEED)
    train=[r for r in rows if r['split_role']=='train'];val=[r for r in rows if r['split_role']=='val']
    val_loader=torch_loader(val,mu,sd,shuffle=False)
    model=import_upstream_xresnet(repo)
    model=model.to('cuda');optim=torch.optim.Adam(model.parameters(),lr=1e-3)
    train_loader=torch_loader(train,mu,sd,shuffle=True)
    # Full one-epoch resource probe, independent of subsequent model initialization.
    t0=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    loss,_,_=iterate_epoch(model,train_loader,optim,'cuda');torch.cuda.synchronize()
    probe={'epoch_runtime_s':time.perf_counter()-t0,'peak_ram_mb':peak_mb(),
           'peak_vram_allocated_mb':torch.cuda.max_memory_allocated()/1e6,
           'peak_vram_reserved_mb':torch.cuda.max_memory_reserved()/1e6,
           'probe_loss_per_record':loss}
    safe_write(model_dir/'m3_probe.json',(json.dumps(probe,indent=2,sort_keys=True)+'\n').encode())
    print('T04_M3_ONE_EPOCH_PREFLIGHT='+json.dumps(probe,sort_keys=True),flush=True)
    del model,optim;torch.cuda.empty_cache()
    top=[]
    for lr in [1e-3,3e-4]:
        seed_all(SEED)
        model=import_upstream_xresnet(repo).to('cuda')
        optim=torch.optim.Adam(model.parameters(),lr=lr)
        early=0;best=-float('inf');best_epoch=0;weight=None
        # The same seed and folds are reused for each candidate.
        train_loader=torch_loader(train,mu,sd,shuffle=True)
        for epoch in range(1,41):
            loss,_,_=iterate_epoch(model,train_loader,optim)
            _,logits,target=iterate_epoch(model,val_loader,None)
            ap=float(average_precision_score(target[:,0],logits[:,0]))
            print(f'T04_M3_LR={lr} EPOCH={epoch} TRAIN_BCE={loss:.9g} VAL_AUPRC_AFIB={ap:.9g}',flush=True)
            if ap>best+1e-12:
                best=ap;best_epoch=epoch;early=0
                weight={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:
                early+=1
                if early>=5:break
        if weight is None:raise RuntimeError('M3_NO_VALID_EPOCH')
        fn=model_dir/f'm3_candidate_lr_{str(lr).replace(".","p")}.pt'
        if fn.exists():
            raise RuntimeError('M3_CANDIDATE_EXISTS_NO_OVERWRITE '+str(fn))
        torch.save(weight,str(fn));top.append((best,lr,best_epoch,fn))
        del model,optim;torch.cuda.empty_cache()
    best,lr,epoch,source=sorted(top,key=lambda x:(-x[0],[1e-3,3e-4].index(x[1])))[0]
    target=model_dir/'m3.pt'
    if target.exists():raise RuntimeError('MODEL_M3_ALREADY_EXISTS_NO_OVERWRITE')
    import shutil;shutil.copyfile(source,target)
    model=import_upstream_xresnet(repo).to('cuda')
    model.load_state_dict(torch.load(str(target),map_location='cpu',weights_only=True));model.eval()
    _,logits,target_y=iterate_epoch(model,val_loader,None)
    lock=youden_threshold(target_y[:,0],logits[:,0]);result={'model':'M3','lr':lr,'epochs_selected':epoch,'val_auprc_afib':best,
                'threshold':lock,'weight_sha256':sha(target),'upstream_commit':GIT_COMMIT,'architecture':'xresnet1d101',
                'input_channels':12,'num_classes':2,'seed':SEED}
    safe_write(model_dir/'m3.json',(json.dumps(result,indent=2,sort_keys=True)+'\n').encode())
    return result,logits

# Evaluate the PTB test exactly once; evaluation marker is created atomically before the first test read.
def evaluate_ptb_once(root,rows,m1m2,scaler,repo,model_dir,validation_predictions):
    import torch
    from scipy.special import expit
    mu=np.array(scaler['mean']);sd=np.array(scaler['sd'])
    fold10_marker=root/'cache/T04/FOLD10_EVALUATION_STARTED.flag'
    if not fold10_marker.is_file() or 'Fold 10 evaluation starts here' not in fold10_marker.read_text(encoding='utf-8'):
        raise RuntimeError('FOLD10_ONCE_MARKER_NOT_PRESENT_BEFORE_TEST_EVALUATION')
    result=[];predictions=[]
    for kind in ('M1','M2'):
        model=m1m2[kind];which=kind
        for fold in ('val','test'):
            xx=[r for r in rows if r['split_role']==fold]
            X,_=design_features(xx,median=np.array(model['impute_medians']),which=kind)
            z=X@np.asarray(model['coef'])+model['intercept']
            result+=model_report_metrics(kind,fold,[int(r['y_AF']) for r in xx],z,[r['patient_id'] for r in xx])
            for r,p in zip(xx,z):predictions.append(dict(model=kind,fold=fold,ecg_id=r['ecg_id'],patient_id=r['patient_id'],y_AF=r['y_AF'],y_AFLT=r['y_AFLT'],af_logit=f'{float(p):.10f}',af_probability=f'{float(expit(p)):.10f}'))
    model=import_upstream_xresnet(repo).to('cuda')
    model.load_state_dict(torch.load(str(model_dir/'m3.pt'),map_location='cpu',weights_only=True));model.eval()
    for fold in ('val','test'):
        xx=[r for r in rows if r['split_role']==fold]
        loader=torch_loader(xx,mu,sd,batch=64,shuffle=False)
        _,z,y=iterate_epoch(model,loader,None)
        result+=model_report_metrics('M3',fold,y[:,0],z[:,0],[r['patient_id'] for r in xx])
        # AUROC of AFLT separately, without an arbitrary probability threshold.
        au=auc_metrics(y[:,1],z[:,1])['AUROC']
        # 2,000 patient-group bootstrap samples for the secondary AFLT AUROC as well.
        from sklearn.metrics import roc_auc_score
        groups={pid:[] for pid in sorted(set(r['patient_id'] for r in xx))}
        for ix,r in enumerate(xx):groups[r['patient_id']].append(ix)
        rg=np.random.default_rng(SEED);keys=list(groups);boots=[];invalid=0
        for _ in range(2000):
            ids=rg.integers(0,len(keys),size=len(keys))
            ix=np.asarray([j for k in ids for j in groups[keys[k]]],dtype=int)
            if len(set(y[ix,1]))!=2:invalid+=1;continue
            boots.append(float(roc_auc_score(y[ix,1],z[ix,1])))
        l=float(np.percentile(boots,2.5)) if boots else float('nan')
        h=float(np.percentile(boots,97.5)) if boots else float('nan')
        result.append(dict(model='M3',fold=fold,metric='AFLT_AUROC',value=f'{au:.12g}' if np.isfinite(au) else 'NA',
                           ci_low=f'{l:.12g}' if np.isfinite(l) else 'NA',
                           ci_high=f'{h:.12g}' if np.isfinite(h) else 'NA',bootstrap_resamples=2000,bootstrap_invalid=invalid))
        for r,p in zip(xx,z):predictions.append(dict(model='M3',fold=fold,ecg_id=r['ecg_id'],patient_id=r['patient_id'],y_AF=r['y_AF'],y_AFLT=r['y_AFLT'],af_logit=f'{float(p[0]):.10f}',af_probability=f'{float(expit(p[0])):.10f}'))
    return result,predictions

def run(root_arg,repo):
    t0=time.perf_counter();root,raw,refs=current_project(root_arg)
    import sklearn,torch,wfdb,scipy
    if not torch.cuda.is_available():raise RuntimeError('NO_CUDA_DEVICE_VISIBLE')
    rows=ptb_records(root,raw['ptb_raw']);seed_all(SEED)
    model_dir=root/'models/T04';model_dir.mkdir(parents=True,exist_ok=True)
    # Stage re-run must reuse saved weights and must not re-evaluate fold10.
    if (model_dir/'MANIFEST.sha256').exists():
        print('T04_MODELS_ALREADY_LOCKED - use t04_score.py --verify-only for deterministic rerun',flush=True)
        return 0
    stamp=sha(Path(__file__))+'|'+MANIFESTS['T01']+'|'+MANIFESTS['T03']
    con=make_feature_cache(root/'cache/T04/features.sqlite',stamp)
    ptb_test=[r for r in rows if r['split_role']=='test']
    ptb_trainval=[r for r in rows if r['split_role']!='test']
    if not ptb_test:raise RuntimeError('PTB_TEST_FOLD_MISSING')
    try:
        # Strict holdout: no fold-10 waveform or RR feature is accessed until all
        # model selection and thresholds are locked using the validation fold.
        cached_ids=set(x[0] for x in con.execute('SELECT record_id FROM features WHERE dataset="ptbxl"'))
        already=len(cached_ids&set(r['record_id'] for r in ptb_test))
        if already:raise RuntimeError('PTB_FOLD10_FEATURE_PREMATURELY_CACHED')
        ptb_trainval=features_for(ptb_trainval,con)
    finally:con.close()
    train=[r for r in ptb_trainval if r['split_role']=='train']
    assert_scaler_train_rows(train)
    mean_path=model_dir/'fold18_scaler.json'
    if mean_path.exists():
        scaler=json.loads(mean_path.read_text())
        if scaler.get('fit_folds')!=list(range(1,9)):raise RuntimeError('SCALER_TRAIN_FOLD_LEAKAGE')
    else:
        mu,sd,n=scaling_batch_stats([r['_stem'] for r in train]);scaler={'fit_folds':list(range(1,9)),
                     'fit_record_count':len(train),'mean':mu.tolist(),'sd':sd.tolist(),'finite_samples_per_lead':n.tolist()}
        safe_write(mean_path,(json.dumps(scaler,indent=2,sort_keys=True)+'\n').encode())
    logistic,preds,split=fit_logistics(ptb_trainval,model_dir)
    m3,logit_val=train_m3(ptb_trainval,model_dir,np.array(scaler['mean']),np.array(scaler['sd']),repo)
    # Lock thresholds into config once all model selections complete.
    config=root/'configs/t04_models.yaml'
    if config.exists():
        config_text=config.read_text(encoding='utf-8-sig')
        if 'threshold_status: pending' not in config_text:raise RuntimeError('T04_CONFIG_THRESHOLD_LOCK_CONFLICT')
        lines=config_text.replace('threshold_status: pending','threshold_status: locked')
        for kind,artifact in [('M1',logistic['M1']),('M2',logistic['M2']),('M3',m3)]:
            lines+=f'\n{kind.lower()}_threshold_logit: {artifact["threshold"]["threshold_logit"]:.15g}\n'
            lines+=f'{kind.lower()}_threshold_probability: {artifact["threshold"]["threshold_probability"]:.15g}\n'
            if kind in ('M1','M2'):lines+=f'{kind.lower()}_selected_C: {artifact["C"]:.15g}\n'
            else:
                lines+=f'm3_selected_lr: {artifact["lr"]:.15g}\n'
                lines+=f'm3_selected_epochs: {artifact["epochs_selected"]}\n'
        oldhash=sha(config)
        tmp=config.with_suffix('.yaml.tmp');tmp.write_text(lines,encoding='utf-8')
        if sha(config)!=oldhash:raise RuntimeError('CONFIG_CHANGED_DURING_TRAIN')
        os.replace(tmp,config)
    # All model hyperparameters and fold-9 thresholds are now fixed. First and only
    # access to fold-10 waveform/feature data begins below this exclusive marker.
    fold10_marker=root/'cache/T04/FOLD10_EVALUATION_STARTED.flag'
    if fold10_marker.exists():raise RuntimeError('FOLD10_ALREADY_EVALUATED_ONCE_DO_NOT_REPEAT')
    with fold10_marker.open('x',encoding='utf-8') as f:
        f.write('Fold 10 evaluation starts here. Do not restart without Director approval.\n')
    print('T04_FOLD10_FIRST_AND_ONLY_ACCESS_START',flush=True)
    con=make_feature_cache(root/'cache/T04/features.sqlite',stamp)
    try:ptb_test=features_for(ptb_test,con)
    finally:con.close()
    rows=ptb_trainval+ptb_test
    metrics,pred=evaluate_ptb_once(root,rows,logistic,scaler,repo,model_dir,preds)
    # Store only after completing patient-level bootstrap CIs and single fold-10 evaluation.
    out=root/'outputs/T04';out.mkdir(parents=True,exist_ok=True)
    safe_write(out/'ptb_fold_metrics.csv',csv_bytes(['model','fold','metric','value','ci_low','ci_high','bootstrap_resamples','bootstrap_invalid'],metrics))
    safe_write(out/'ptb_fold_predictions.csv',csv_bytes(['model','fold','ecg_id','patient_id','y_AF','y_AFLT','af_logit','af_probability'],pred))
    qc=summarize_feature_qc(rows)
    safe_write(out/'preprocessing_qc_ptb.csv',csv_bytes(['dataset','label_group','N','QRS_FAIL','qrs_fail_rate','nan_affected_records'],qc))
    # Model archive manifest: include all files except any temporary work (no path escaping).
    model_files=sorted(p for p in model_dir.iterdir() if p.is_file() and p.name!='MANIFEST.sha256')
    m=''.join(f'{sha(p)}  {p.name}\n' for p in model_files).encode()
    safe_write(model_dir/'MANIFEST.sha256',m)
    print('T04_MODELS_LOCKED manifest_sha256='+sha(model_dir/'MANIFEST.sha256'),flush=True)
    print('T04_TRAIN_RUNTIME_S='+f'{time.perf_counter()-t0:.3f}'+' peak_rss_mb='+str(peak_mb()),flush=True)
    return 0

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',required=True);p.add_argument('--repo',required=True)
    a=p.parse_args()
    try:sys.exit(run(a.project_root,a.repo))
    except Exception as e:print('T04_TRAIN_FAIL='+type(e).__name__+': '+str(e),file=sys.stderr,flush=True);sys.exit(2)
