import argparse,ast,datetime,hashlib,json,os,re,sys,time,traceback
from pathlib import Path
import numpy as np
from t11c_io import req,sha,read,unique,safe,manifest,write_csv,dump,physical,stem_for
from t11c_arch import pinned_sources,verify_port,new_model
from t11c_pool import deterministic_pooling,cuda_pool_smoke
from t11c_h3 import analyze,MODELS,RULE
PIN='78eb3227f682bc6ddb8545d4d8431e50c34c6e97baede64bf420079b4d0c5158'
CPSC_PIN='7790cc4a78dfbec2fc5e4dcdc67a6e2ee4d27a9d814812e05c5941e3a445b880'
SEED=20261120
SPECS=('AMENDMENT_A5_ANALYSIS_SPEC.md','AMENDMENT_A6_EXTENSION_SPEC.md','AMENDMENT_A7_ROBUSTNESS_MIMIC_SPEC.md','AMENDMENT_A8_SECOND_SOURCE_SPEC.md')
COUNTS={'LSAS':4895,'SPH':12253,'GEORGIA':5017,'MIMIC':80634}
def log(*x):print(*x,flush=True)
def binary(x):
    req(str(x).strip() in ('0','1','0.0','1.0'),'NONBINARY_LABEL '+str(x));return int(float(x))
def select_col(rows,choices,tag):
    cols=[c for c in choices if c in rows[0]];req(cols,'COLUMN_MISSING '+tag+' choices='+str(choices)+' actual='+str(list(rows[0])))
    # Multiple recognized aliases must agree where used; do not guess differing fields.
    req(all(all(str(r[c]).strip()==str(r[cols[0]]).strip() for c in cols[1:]) for r in rows),'COLUMN_AMBIGUOUS '+tag+' '+str(cols));log('T11C_COLUMN',tag,cols[0]);return cols[0]
def id_num(v):
    s=str(v).strip();m=re.fullmatch(r'0*(\d+)(?:\.0)?',s) or re.search(r'(?:^|/)(\d+)_(?:hr|lr)(?:\.(?:hea|dat))?$',s.replace('\\','/')) or re.fullmatch(r'(?:ptbxl:)(\d+)',s,re.I);req(m is not None,'PTBXL_ID_FORMAT '+s);return int(m[1])
def ptb_labels(r,m):
    # Only invoked after fold-10 rows have been excluded. SCP diagnostic code
    # presence is checked against both frozen binary labels; no inferred AFL
    # via subtraction (AFIB and AFLT can coexist).
    rid=r['record_id']
    try: codes=ast.literal_eval(m['scp_codes'])
    except (ValueError,SyntaxError,KeyError,TypeError) as exc:
        raise RuntimeError('T11C_PTBXL_SCP_PARSE '+rid) from exc
    req(isinstance(codes,dict) and all(isinstance(k,str) and type(v) in (int,float) and np.isfinite(v) for k,v in codes.items()),'PTBXL_SCP_SCHEMA '+rid)
    a=int('AFIB' in codes);l=int('AFLT' in codes)
    req(a==binary(r['y_AF']) and (a|l)==binary(r['y_AFAFL']),'PTBXL_SCP_FROZEN_MISMATCH '+rid+f' AFIB={a} AFLT={l}')
    for c in ('AFIB','afib','label_AFIB','label_afib','afib_label','AFIB_label','af'):
        if c in r:req(binary(r[c])==a,'PTBXL_AF_ALIAS '+rid)
    for c in ('AFLT','aflt','afl','label_AFLT','label_aflt','aflt_label','AFLT_label'):
        if c in r:req(binary(r[c])==l,'PTBXL_AFL_ALIAS '+rid)
    return a,l

def ptb_metadata(root,raw):
    rows=read(root/'outputs/T03/ptbxl_labels.csv','y_AF y_AFAFL filename_hr');req(rows,'PTBXL_EMPTY');ic=select_col(rows,('ecg_id','record_id'),'PTBXL_ID') if not ('ecg_id' in rows[0] and 'record_id' in rows[0]) else 'ecg_id';fc=select_col(rows,('strat_fold','fold','fold_id'),'PTBXL_FOLD')
    # Find the official metadata only inside a PTB-XL-named raw subtree.
    bases=[p for p in raw.iterdir() if p.is_dir() and re.search(r'ptb.?xl',p.name,re.I)];dbs=[q for p in bases for q in p.rglob('ptbxl_database.csv')];req(len(dbs)==1,'PTBXL_DATABASE_NOT_UNIQUE '+str(dbs));db=dbs[0];req(db.resolve().is_relative_to(raw.resolve()),'PTBXL_DB_ESCAPE');meta=read(db,'ecg_id strat_fold filename_hr scp_codes');mm={id_num(r['ecg_id']):r for r in meta};req(len(mm)==len(meta),'PTBXL_DB_DUPLICATE');seen=set();train=[];val=[];forbid=set()
    # Check fold assignment before interpreting any labels; no fold-10 waveform or scores.
    for r in rows:
        rid=id_num(r[ic]);req(rid not in seen and rid in mm,'PTBXL_JOIN '+str(rid));seen.add(rid);m=mm[rid];f=int(float(r[fc]));req(f==int(m['strat_fold']) and 1<=f<=10,'PTBXL_FOLD_MISMATCH '+str(rid))
        if 'ecg_id' in r and 'record_id' in r:req(id_num(r['record_id'])==rid,'PTBXL_ID_ALIAS')
        if f==10:forbid.add(str(rid));continue
        req(r['filename_hr'].replace('\\','/')==m['filename_hr'].replace('\\','/'),'PTBXL_FILENAME_JOIN '+str(rid))
        rr=dict(r,record_id=str(rid),split='train' if f<=8 else 'val',filename_hr=m['filename_hr'],fold=f);(train if f<=8 else val).append(rr)
    req(train and val and forbid,'PTBXL_SPLIT_EMPTY');joined=train+val
    for r in joined:
        r['af'],r['afl']=ptb_labels(r,mm[int(r['record_id'])]);p=safe(db.parent,r['filename_hr']);req(re.fullmatch(r'records500/\d+/\d+_hr',r['filename_hr'].replace('\\','/')) is not None,'PTBXL_FILENAME_HR '+r['filename_hr']);req(p.with_suffix('.hea').is_file() and p.with_suffix('.dat').is_file(),'PTBXL_WAVEFORM_MISSING '+str(p));r['stem']=str(p)
    for role,rr in (('train',train),('val',val)):
        log('T11C_HF1_PTBXL_LABEL_COUNTS',role,json.dumps(dict(n=len(rr),AFIB=sum(r['af'] for r in rr),AFLT=sum(r['afl'] for r in rr),both=sum(r['af'] and r['afl'] for r in rr),neither=sum(not (r['af'] or r['afl']) for r in rr)),sort_keys=True))
    log('T11C_HF1_SCP_FROZEN_LABELS_PASS',len(joined),'FOLD10_LABEL_INTERPRETATION=NO')
    req(not ({r['record_id'] for r in joined}&forbid),'PTBXL_TEST_LEAK');log('T11C_PTBXL_SPLIT',len(train),len(val),len(forbid),'FOLD10_DEFERRED=YES');return train,val,forbid,db

def ptb_read(r,allowed,forbidden,t08):
    req(r['record_id'] in allowed and r['record_id'] not in forbidden and r['split'] in ('train','val') and 1<=r['fold']<=9,'PTBXL_TEST_BLOCKED')
    import wfdb
    p=Path(r['stem']);h=wfdb.rdheader(str(p));req(h.fs==500 and h.n_sig==12 and h.sig_len>=5000 and all(z==p.name+'.dat' for z in h.file_name),'PTBXL_HEADER '+str(p));ix=t08.checked_lead_order(h.sig_name);req(np.isfinite(h.adc_gain).all() and np.all(np.asarray(h.adc_gain)!=0),'PTBXL_GAIN');x=wfdb.rdrecord(str(p),physical=True,sampto=5000,return_res=32);a=np.asarray(x.p_signal[:,ix],np.float32);u=[str(x.units[j]).strip().lower().replace('μ','u').replace('µ','u') for j in ix];f={'mv':1.,'uv':.001,'v':1000.};req(all(v in f for v in u),'PTBXL_UNIT');a*=np.asarray([f[v] for v in u],np.float32);req(a.shape==(5000,12),'PTBXL_SHAPE');return a

def targets(root,raw,t08):
    meta,_=t08.load_metadata(root,raw);out={}
    for ds in COUNTS:
        if ds=='LSAS':
            rr=read(root/'outputs/T04/a4_split_manifest.csv','record_id category_v2 split_a4');rr=[dict(r,split=r['split_a4'],category=r['category_v2']) for r in rr]
        elif ds=='MIMIC':
            rr=read(root/'outputs/T11A/split_mimic.csv','subject_id study_id waveform_path category y_AF y_ALL split');rr=[dict(r,record_id=r['subject_id']) for r in rr];req(len(rr)==161270,'MIMIC_N')
        else:
            rr=read(root/f'outputs/T08/split_{ds.lower()}.csv','record_id category y_AF y_ALL split');mm=unique(meta[ds]);rr=[{**mm[r['record_id']],**r} for r in rr]
        unique(rr);cal=[r for r in rr if r['split']=='calibration'];forbidden={r['record_id'] for r in rr if r['split']!='calibration'};allowed={r['record_id'] for r in cal};req(len(cal)==COUNTS[ds] and not allowed&forbidden,'TARGET_SCOPE '+ds);req(ds!='MIMIC' or len(forbidden)==80636,'MIMIC_TEST_N');out[ds]=(cal,allowed,forbidden)
        for r in cal:
            if ds=='SPH':req(safe(raw,'SPH_figshare_5779802_v1/extracted_records/'+r['record_id']+'.h5').is_file(),'SPH_PATH '+r['record_id'])
            else:stem_for(raw,r,ds)
        log('T11C_TARGET',ds,len(cal),len(forbidden))
    return out

def join_scores(p,cal,allowed,forbidden,cols):
    rr=read(p,'record_id category_v2 '+' '.join(c for pair in cols.values() for c in pair));d=unique(rr);req(set(d)==allowed and not set(d)&forbidden,'SCORE_ID_SET '+str(p));result={}
    from scipy.special import expit
    for m,(lc,pc) in cols.items():
        s=np.array([float(d[r['record_id']][lc]) for r in cal]);pr=np.array([float(d[r['record_id']][pc]) for r in cal]);req(np.isfinite(s).all() and np.isfinite(pr).all() and np.max(np.abs(expit(s)-pr))<=1e-8,'SCORE_PROBABILITY '+str(p));result[m]=s
    req(all(d[r['record_id']]['category_v2']==r['category'] for r in cal),'SCORE_CATEGORY '+str(p));return result

def weight_files(root,include_new=False):
    folders=[root/'models/T04',root/'models/T11B']+([root/'models/T11C'] if include_new else []);files=[]
    for folder in folders:
        req(folder.is_dir(),'MODEL_FOLDER '+str(folder));files.extend(p for p in folder.rglob('*') if p.is_file() and '_superseded' not in '/'.join(p.relative_to(folder).parts) and (p.suffix.lower() in ('.pt','.pth','.onnx','.pkl','.joblib','.safetensors') or p.name in ('m1.json','m2.json') or 'scaler' in p.name.lower()))
    return sorted(set(files))
def frozen_snapshot(root,paths):return {p.relative_to(root).as_posix() if p.is_relative_to(root) else str(p):sha(p) for p in sorted(set(paths))}
def check_snapshot(root,receipt):
    for rel,h in receipt.items():req(sha(root/rel)==h,'FROZEN_DRIFT '+rel)
def write_manifest(folder):
    p=folder/'MANIFEST.sha256';req(not p.exists(),'MANIFEST_ALREADY_EXISTS');files=sorted(q for q in folder.rglob('*') if q.is_file() and q!=p);p.write_text(''.join(f'{sha(q)}  {q.relative_to(folder).as_posix()}\n' for q in files),encoding='utf-8');return sha(p)
def run(root):
    import torch,yaml
    from sklearn.metrics import average_precision_score,roc_curve
    from scipy.special import expit
    import t08_extension as t08
    from t04_model import seed_all
    from t04_signal import apply_scaler
    out=root/'outputs/T11C';md=root/'models/T11C';raw=(root.parent/'Shared_Data/raw').resolve();req(raw.is_dir(),'RAW_MISSING')
    cfg=yaml.safe_load((root/'configs/t11c.yaml').read_text());req(cfg==dict(seed=SEED,batch_size=64,lr=[.001,.0003],epochs=40,patience=5,bootstrap=2000,source_test=False,target_test=False),'CONFIG_DRIFT')
    old=yaml.safe_load((root/'configs/t04_models.yaml').read_text(encoding='utf-8-sig'))
    for k,v in dict(project_id='NCHU_5090_A03',benchmark_commit='cdbf4e66d7e57d9b6a2657b6024716212b8d0afa',m3_optimizer='Adam',m3_lr_grid=[.001,.0003],m3_epochs_max=40,m3_patience=5,m3_batch_size=64,train_folds=list(range(1,9)),selection_fold=9,single_test_fold=10,sample_rate_hz=500,duration_seconds=10,lead_count=12).items():req(old.get(k)==v,'T04_CONFIG '+k)
    log('T11C_PART0=SKIPPED_PENDING_CONFIRMATION CPSC_INTERNAL_TEST_OPENED=NO');log('T11C_PTBXL_FOLD10=DEFERRED_TEST_SEAL');req(torch.cuda.is_available(),'CUDA_MISSING');log('T11C_GPU',torch.cuda.get_device_name())
    t08cfg=yaml.safe_load((root/'configs/t08_extension.yaml').read_text());t08.gate(root,t08cfg);manifest(root/'outputs/T08','e487cbd3616b2b5c5892bfb6481790cd817986780355cb4470dd3d429f763a97');manifest(root/'outputs/T11A',PIN);manifest(root/'outputs/T11B');manifest(root/'models/T11B');req(sha(root/'models/T11B/m3cpsc.pt')==CPSC_PIN,'M3CPSC_PIN');card=json.loads((root/'models/T11B/model_card.json').read_text());req(float(card['threshold_logit'])==-1.8853788375854492,'M3CPSC_THRESHOLD');cpsc=read(root/'outputs/T11B/split_cpsc.csv','record_id af afl split');unique(cpsc);req(sum(r['split']=='internal_test' for r in cpsc)==886,'CPSC_INTERNAL_TEST_N')
    specs=[root/'plan'/f for f in SPECS];req(all(p.is_file() for p in specs),'AMENDMENT_MISSING '+str([str(p) for p in specs if not p.is_file()]))
    # A7.1 may be separate or integrated. Freeze the order's exact rule plus any separate A7.1 spec.
    extra=[p for p in (root/'plan').glob('AMENDMENT_A7*') if p not in specs and p.is_file()];specs+=extra
    req(all((root/'models/T04'/f).is_file() for f in ('m1.json','m2.json','m3.pt','fold18_scaler.json')) and (root/'models/T11B/cpsc_scaler.json').is_file(),'FROZEN_MODEL_OR_SCALER_MISSING')
    scp=root/'models/T04/fold18_scaler.json';sc=json.loads(scp.read_text());req(sc.get('fit_folds')==list(range(1,9)),'SCALER_FIT_FOLDS');req(np.asarray(sc['mean']).shape==(12,) and np.asarray(sc['sd']).shape==(12,) and np.isfinite(sc['mean']).all() and np.isfinite(sc['sd']).all() and np.all(np.asarray(sc['sd'])>0),'SCALER_VALUES')
    train,val,ptb_forbid,db=ptb_metadata(root,raw);tg=targets(root,raw,t08);sources,archive_hash=pinned_sources(root)
    before_paths=specs+weight_files(root)+[db,root/'configs/t04_models.yaml',root/'configs/t08_extension.yaml',root/'outputs/T03/ptbxl_labels.csv',root/'outputs/T04/a4_split_manifest.csv',root/'outputs/T08/split_sph.csv',root/'outputs/T08/split_georgia.csv',root/'outputs/T11A/split_mimic.csv',root/'outputs/T11A/scores_mimic_calibration.csv',root/'outputs/T11B/split_cpsc.csv',root/'models/T11B/model_card.json']
    for ds,(cal,al,ft) in tg.items():
        p=root/f'outputs/T11B/scores_{ds.lower()}_calibration_m3cpsc.csv';join_scores(p,cal,al,ft,{'M3-CPSC':('M3CPSC_AF_logit','M3CPSC_AF_probability')});before_paths.append(p)
    for f in ('outputs/T08/MANIFEST.sha256','outputs/T11A/MANIFEST.sha256','outputs/T11B/MANIFEST.sha256','models/T11B/MANIFEST.sha256'):before_paths.append(root/f)
    receipt=frozen_snapshot(root,before_paths);dump(out/'frozen_inputs.json',receipt)
    mc,ma,mf=tg['MIMIC'];mc=sorted(mc,key=lambda r:r['record_id']);a=np.array([binary(r['y_AF']) for r in mc]);l=np.array([binary(r['y_ALL']) for r in mc]);req(np.all(a<=l),'MIMIC_LABEL_ORDER');old_scores=join_scores(root/'outputs/T11A/scores_mimic_calibration.csv',mc,ma,mf,{m:(m+'_AF_logit',m+'_AF_probability') for m in ('M1','M2','M3')});old_scores.update(join_scores(root/'outputs/T11B/scores_mimic_calibration_m3cpsc.csv',mc,ma,mf,{'M3-CPSC':('M3CPSC_AF_logit','M3CPSC_AF_probability')}))
    seed_all(SEED);torch.use_deterministic_algorithms(True);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False;cuda_pool_smoke();counts={}
    for name in ('M4','M5'):
        counts[name]=verify_port(sources,name);seed_all(SEED);m=new_model(name).cuda().train();x=torch.zeros(64,12,5000,device='cuda');y=torch.zeros(64,2,device='cuda')
        with deterministic_pooling():z=m(x);req(z.shape==(64,2),'SMOKE_SHAPE');torch.nn.functional.binary_cross_entropy_with_logits(z,y,reduction='sum').backward()
        req(all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in m.parameters()),'SMOKE_GRAD '+name);del m,x,y,z;torch.cuda.empty_cache();log('T11C_MODEL_BACKWARD_PASS',name)
    log('T11C_PREFLIGHT_PASS TEST_OPENED=NO')
    def tensor(x):
        z,_=apply_scaler(x,sc['mean'],sc['sd']);req(z.shape==(12,5000) and z.dtype==np.float32 and np.isfinite(z).all(),'SCALED_TENSOR');return z
    allowed={r['record_id'] for r in train+val}
    # Preallocate arrays to avoid a temporary duplicate of the full training set.
    def arrays(rr):
        xx=np.empty((len(rr),12,5000),np.float32);yy=np.empty((len(rr),2),np.float32)
        for i,r in enumerate(rr):
            xx[i]=tensor(ptb_read(r,allowed,ptb_forbid,t08));yy[i]=(r['af'],r['afl'])
            if (i+1)%2048==0 or i+1==len(rr):log('T11C_PTBXL_LOAD',r['split'],i+1,len(rr))
        return xx,yy
    X,Y=arrays(train);V,W=arrays(val);req(len(np.unique(W[:,0]))==2,'VAL_CLASSES')
    def predict(m,x):
        m.eval();rs=[]
        with torch.inference_mode():
            for i in range(0,len(x),64):rs.append(m(torch.from_numpy(x[i:i+64]).cuda()).cpu().numpy())
        z=np.concatenate(rs);req(z.shape==(len(x),2) and np.isfinite(z).all(),'PREDICTION_SHAPE');return z
    cards={}
    for name in ('M4','M5'):
        start=time.perf_counter();torch.cuda.reset_peak_memory_stats();best=None;history=[]
        for lr in cfg['lr']:
            seed_all(SEED);m=new_model(name).cuda();opt=torch.optim.Adam(m.parameters(),lr=lr);rng=np.random.default_rng(SEED);top=-1.;stale=0;state=None
            for epoch in range(1,41):
                m.train();losses=[];order=rng.permutation(len(X));req(len(order)%64!=1,'SINGLETON_TRAIN_BATCH_STOP')
                with deterministic_pooling():
                    for i in range(0,len(order),64):
                        ix=order[i:i+64];opt.zero_grad(set_to_none=True);z=m(torch.from_numpy(X[ix]).cuda());loss=torch.nn.functional.binary_cross_entropy_with_logits(z,torch.from_numpy(Y[ix]).cuda(),reduction='sum');req(torch.isfinite(loss).item(),'LOSS_NONFINITE');loss.backward();opt.step();losses.append(float(loss.detach()))
                z=predict(m,V);ap=float(average_precision_score(W[:,0],z[:,0]));rec=dict(model=name,lr=lr,epoch=epoch,train_loss_batch_sum_mean=float(np.mean(losses)),val_auprc=ap);history.append(rec);log('T11C_EPOCH',rec)
                if ap>top:top=ap;stale=0;state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()};be=epoch
                else:stale+=1
                if stale>=5:break
            req(state is not None,'NO_BEST_STATE');
            if best is None or top>best[0]:best=(top,lr,be,state)
            del m,opt;torch.cuda.empty_cache()
        elapsed=time.perf_counter()-start;peak=torch.cuda.max_memory_allocated();m=new_model(name).cuda();m.load_state_dict(best[3],strict=True);z=predict(m,V)[:,0];fpr,tpr,th=roc_curve(W[:,0],z);ix=np.flatnonzero(np.isfinite(th));req(len(ix)>0,'YOUDEN');threshold=float(th[ix[np.argmax((tpr-fpr)[ix])]]);p=md/(name.lower()+'.pt');torch.save(best[3],p);write_csv(out/f'training_history_{name.lower()}.csv',history)
        card=dict(model=name,architecture='inception1d' if name=='M4' else 'resnet1d_wang',params=counts[name],benchmark_archive_sha256=archive_hash,seed=SEED,lr=best[1],epoch=best[2],val_auprc=best[0],threshold_logit=threshold,weights_sha256=sha(p),scaler_sha256=sha(scp),loss_reduction='sum',train_n=len(train),val_n=len(val),fold10_n=len(ptb_forbid),fold10_status='DEFERRED_TEST_SEAL',training_runtime_s=elapsed,peak_vram_bytes=peak);dump(md/f'model_card_{name.lower()}.json',card);cards[name]=card;log('T11C_MODEL_LOCKED',card)
        for ds,(cal,al,ft) in tg.items():
            scores=[];lc=name+'_AF_logit';pc=name+'_AF_probability'
            for i in range(0,len(cal),64):
                batch=cal[i:i+64];x=np.stack([tensor(physical(raw,r,ds,t08,al,ft)) for r in batch]);z=predict(m,x)[:,0]
                for r,v in zip(batch,z):scores.append(dict(record_id=r['record_id'],category_v2=r['category'],**{lc:f'{float(v):.10f}',pc:f'{float(expit(float(v))):.10f}'}))
                if i%1024==0 or i+64>=len(cal):log('T11C_CAL_PROGRESS',name,ds,min(i+64,len(cal)),len(cal))
            req(set(unique(scores))==al and not set(unique(scores))&ft,'SCORE_SCOPE '+ds);p=out/f'scores_{ds.lower()}_calibration_{name.lower()}.csv';write_csv(p,scores);join_scores(p,cal,al,ft,{name:(lc,pc)})
            if ds=='MIMIC':old_scores.update(join_scores(p,mc,ma,mf,{name:(lc,pc)}))
        del m;torch.cuda.empty_cache()
    del X,Y,V,W
    ordered={m:old_scores[m] for m in MODELS};req(set(old_scores)==set(MODELS),'H3_MODEL_SET');results=[]
    for j in (1,2):
        b,au=analyze(ordered,a,l,reps=2000,progress=lambda k,bad:log('T11C_H3_BOOTSTRAP',j,k,2000,bad),fail_sink=lambda b:(out/f'H3_FAILED_RUN{j}.csv').write_bytes(b));results.append((b,au));(out/f'H3_run{j}.csv').write_bytes(b);(out/f'H3_bootstrap_audit_run{j}.csv').write_bytes(au)
    req(results[0]==results[1],'H3_DETERMINISM');(out/'H3_PRECOMPUTED.csv').write_bytes(results[0][0]);log('T11C_H3_DETERMINISM_PASS=YES')
    # Freeze only after independent score-scope, old manifests and receipt verification.
    t08.gate(root,t08cfg);manifest(root/'outputs/T08');manifest(root/'outputs/T11A',PIN);manifest(root/'outputs/T11B');manifest(root/'models/T11B');check_snapshot(root,receipt)
    for ds,(cal,al,ft) in tg.items():
        for m in ('M4','M5'):join_scores(out/f'scores_{ds.lower()}_calibration_{m.lower()}.csv',cal,al,ft,{m:(m+'_AF_logit',m+'_AF_probability')})
    testlist=out/'mimic_test_subject_ids.txt';testlist.write_bytes(('\n'.join(sorted(mf))+'\n').encode());req(len(mf)==80636,'MIMIC_TEST_ID_COUNT');modelmanifest=write_manifest(md)
    files=specs+weight_files(root,True)+[out/'H3_PRECOMPUTED.csv',testlist,md/'MANIFEST.sha256',md/'model_card_m4.json',md/'model_card_m5.json'];files+=sorted(out.glob('scores_*_calibration_*.csv'))
    frozen=frozen_snapshot(root,files);stamp=datetime.datetime.now(datetime.timezone.utc).isoformat();p=out/'FREEZE_PRE_T12.txt';p.write_text('UTC='+stamp+'\nSCOPE=CALIBRATION_ONLY\nORDER_COMPLETE=NO\nPTBXL_FOLD10_DEFERRED=YES\nCPSC_INTERNAL_TEST=SKIPPED_PENDING_CONFIRMATION\nTEST_OPENED=NO\nH3_RULE='+RULE+'\nT12_AUTHORIZATION=NOT_GRANTED\n'+''.join(f'{h}  {rel}\n' for rel,h in sorted(frozen.items())),encoding='utf-8');om=write_manifest(out)
    report=root/'reports/NCHU_5090_A03-T11C_REPORT.md';req(not report.exists(),'REPORT_EXISTS');report.parent.mkdir(parents=True,exist_ok=True);report.write_text('# T11C calibration-only execution\n\n'+json.dumps(cards,indent=2)+'\n\nH3 rule: '+RULE+'\n\nH3 repeated analysis: byte-identical. PTB-XL fold 10 deferred by test seal; CPSC internal test skipped pending confirmation. Freeze receipt records calibration artifacts only and does not authorize T12.\n\nOutput manifest SHA-256: '+om+'\nModel manifest SHA-256: '+modelmanifest+'\n',encoding='utf-8');log('T11C_FREEZE_PRE_T12_SHA256',sha(p));log('T11C_MANIFEST_SHA256',om,modelmanifest);log('T11C_PASS SCOPE=CALIBRATION_ONLY ORDER_COMPLETE=NO PTBXL_FOLD10_DEFERRED=YES CPSC_INTERNAL_TEST=SKIPPED_PENDING_CONFIRMATION TEST_OPENED=NO')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',required=True);a=p.parse_args();root=Path(a.project_root).resolve()
    try:
        req(root.name=='NCHU_5090_A03','ROOT');out=root/'outputs/T11C';md=root/'models/T11C';req(not out.exists() and not md.exists() and not (root/'reports/NCHU_5090_A03-T11C_REPORT.md').exists(),'OUTPUT_EXISTS_STOP');out.mkdir(parents=True);md.mkdir(parents=True);run(root)
    except Exception:traceback.print_exc();log('T11C_FAIL TEST_OPENED=NO PARTIAL_OUTPUT_PRESERVED=YES');sys.exit(2)
