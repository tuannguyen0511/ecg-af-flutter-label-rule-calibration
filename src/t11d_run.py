"""T11D: one-time, source-domain evaluation only. No training or target data access."""
import argparse,ast,csv,datetime,json,os,re,sys,time,traceback,zipfile
from pathlib import Path
import numpy as np
from t11d_scope import req,sha,read,unique,binary,source_stem,read_wave,refuse_existing,begin_once
from t11d_metrics import analyze
PROJECT='NCHU_5090_A03'; COMMIT='cdbf4e66d7e57d9b6a2657b6024716212b8d0afa'
WEIGHTS={'M3-CPSC':('models/T11B/m3cpsc.pt','7790cc4a78dfbec2fc5e4dcdc67a6e2ee4d27a9d814812e05c5941e3a445b880'),'M4':('models/T11C/m4.pt','6f7b21c74d22bf86da5a7a6fe4986c7dec8c455a4a8a972d290ff275b84f2862'),'M5':('models/T11C/m5.pt','01d4b56477d9c673ed2a341260571e6b02be37e24f3ae8b30b5f43d79bec58ad')}
PINS={'outputs/T11B/MANIFEST.sha256':'90a1702721519d395819d32492707cbadcff2dc0d78275641f7ff6c38fa31a12','models/T11B/MANIFEST.sha256':'00e9b5e866c88f5fcb45e7f2e72b4c208b6af476bbabfd1e32b6d7c0ab814fbd','outputs/T11C/MANIFEST.sha256':'2851115576a9a4c1aafec009855da368e1334eadb91ff9db98580891ec999ead','models/T11C/MANIFEST.sha256':'0f8710474a3ebf69d76c5d59b613f908e8fbe10655ffd3f38b131b268dc30cfd','outputs/T11C/FREEZE_PRE_T12.txt':'73765d7fe363d059d16a8c8b8985c53d2fda842c950b2c61313d915b64af7b86','src/t11c_arch.py':'798e41604fb82c65afa158a35e3e95abe31dd1650e2bd5db7781de24970de00a','src/t11c_io.py':'4ccc8f6e2413921aaa7576ee18cf85be2bc3a28c20daa6723ce8b8608108efa1','src/t04_model.py':'0951a3c8a381600a213c3f8650a0abc999b5220370ffaa30db83e5d058bcdf55','src/t04_signal.py':'1d6d17887919ed9454790fd85e5fccd2ce2134c660826a15668b120360f1c624','src/t04_xresnet1d.py':'a0d8b6cfa5e9e91b05ff0ecee1de724af50b3f245b0ac8dae27c39424d0053e5','src/t04_common.py':'386b1b9a94eabc35a3f96f8876afa19e5a6c51a7e67e4202c116f36db6985a63','src/t07b_common.py':'ffc467a5b0f77445a3b3bb7ad73c591e9f67df7257fff3128b9f0159696ae455','src/t04_e1_support.py':'b6076a3dd8d05006ac7d5376e7817ee6dc03e47fe69d63ec2091bca552ed53ee','configs/t04_models.yaml':'62393365746d4ea4af7d9e124eb296ca880791d1fcd3b8acf2704daf24f4a99b'}
TH=-1.8853788375854492

def log(*a):print(*a,flush=True)
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def js(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def manifest_entries(p):
    result={}
    for line in p.read_text(encoding='utf-8-sig').splitlines():
        m=re.fullmatch(r'([a-fA-F0-9]{64})\s+\*?(.+)',line)
        if m:
            key=m[2].replace('\\','/').removeprefix('./');req(key not in result,'DUPLICATE_MANIFEST_PATH '+key);result[key]=m[1].lower()
    req(result,'EMPTY_RECEIPT '+str(p));return result

def member(root,receipt,rel):
    p=root/receipt;d=manifest_entries(p);short=(root/rel).relative_to(p.parent).as_posix() if (root/rel).is_relative_to(p.parent) else rel
    keys=[k for k in dict.fromkeys([rel,short]) if k in d];req(len(keys)==1,'MISSING_OR_AMBIGUOUS_RECEIPT_ENTRY '+receipt+' '+rel);actual=sha(root/rel);req(actual==d[keys[0]],'RECEIPT_HASH '+rel);log('T11D_MEMBER_PASS',rel,actual);return actual

def csv_write(p,rows):
    req(rows,'EMPTY_OUTPUT '+str(p));temp=p.with_suffix('.tmp');req(not p.exists() and not temp.exists(),'OUTPUT_EXISTS '+str(p))
    with temp.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows);f.flush();os.fsync(f.fileno())
    os.replace(temp,p)

def numeric_id(x):
    v=str(x).strip();req(re.fullmatch(r"\d+(?:\.0+)?",v) is not None,"INVALID_NUMERIC_ID "+v);return int(v.split(".")[0])

def source_rows(root,raw):
    cps=read(root/'outputs/T11B/split_cpsc.csv','record_id af afl split');unique(cps,'record_id');req(len(cps)==8832 and set(r['split'] for r in cps)=={'train','val','internal_test'},'CPSC_SPLIT_SCHEMA');rows=[]
    for n in ('cpsc_2018','cpsc_2018_extra'):
        rows+=read(root/f'outputs/T07/labels_cinc_{n}.csv','record_id source_folder af afl signal_sha256 unreadable fs_hz n_leads duration_s')
    labels=unique(rows,'record_id');c=[]
    for r in cps:
        if r['split']!='internal_test':continue
        req(r['record_id'] in labels,'CPSC_JOIN '+r['record_id']);m=labels[r['record_id']];req(binary(r['af'])==binary(m['af']) and binary(r['afl'])==binary(m['afl']) and m['unreadable']=='0' and re.fullmatch('[a-f0-9]{64}',m['signal_sha256']) and float(m['fs_hz'])==500 and float(m['n_leads'])==12 and float(m['duration_s'])>=10,'CPSC_LABEL_GEOMETRY '+r['record_id']);c.append(dict(m,**r,source='CPSC',y_af=binary(r['af']),y_afl=binary(r['afl'])))
    req(len(c)==886,'CPSC_N '+str(len(c)))
    p=read(root/'outputs/T03/ptbxl_labels.csv','ecg_id patient_id strat_fold split_role y_AF y_AFAFL filename_hr');unique(p,'ecg_id');req(len(p)==21799,'PTBXL_TOTAL')
    db=raw/'PTB-XL_v1.0.3/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/ptbxl_database.csv';req(db.resolve().is_relative_to(raw) and db.resolve()==db.absolute(),'PTBXL_DB_PATH');m=read(db,'ecg_id patient_id strat_fold filename_hr scp_codes');mm={numeric_id(r['ecg_id']):r for r in m};req(len(mm)==len(m)==len(p),'PTBXL_META_N');t=[]
    for r in p:
        if int(r['strat_fold'])!=10:continue
        rid=numeric_id(r['ecg_id']);req(rid in mm,'PTBXL_JOIN '+str(rid));a=mm[rid];req(int(a['strat_fold'])==10 and numeric_id(a['patient_id'])==numeric_id(r['patient_id']) and r['filename_hr'].replace('\\','/')==a['filename_hr'].replace('\\','/'),'PTBXL_META_MISMATCH '+str(rid));req(str(r['patient_id']).strip(),'PATIENT_ID');codes=ast.literal_eval(a['scp_codes']);req(isinstance(codes,dict) and all(isinstance(k,str) and type(v) in (int,float) and np.isfinite(v) for k,v in codes.items()),'SCP_SCHEMA '+str(rid));af=int('AFIB' in codes);afl=int('AFLT' in codes);req(af==binary(r['y_AF']) and (af|afl)==binary(r['y_AFAFL']),'SCP_FROZEN_MISMATCH '+str(rid));t.append(dict(r,record_id=str(rid),patient_id=str(numeric_id(r['patient_id'])),source='PTBXL',split='fold10',fold=10,filename_hr=a['filename_hr'].replace('\\','/'),y_af=af,y_afl=afl))
    req(len(t)==2198,'PTBXL_FOLD10_N '+str(len(t)));req(len({r['record_id'] for r in t})==len(t),'PTBXL_DUPLICATE');c.sort(key=lambda r:r['record_id']);t.sort(key=lambda r:int(r['record_id']));allowed={(r['source'],r['record_id']) for r in c+t};req(len(allowed)==3084,'ALLOWLIST_N')
    for r in c+t:source_stem(raw,r,allowed)
    log('T11D_SOURCE_COUNTS CPSC=886 PTBXL=2198 PTBXL_PATIENTS='+str(len({r['patient_id'] for r in t})));return c,t,allowed,db

def norm(x):return re.sub('[^a-z0-9]','',str(x).lower())
def reference_rows(p):
    rows=read(p,'');out=[]
    for r in rows:
        d={norm(k):v for k,v in r.items()};models=[norm(d[k]) for k in ('model','modelid','modelname','architecture','method') if k in d];folds=[norm(d[k]) for k in ('fold','stratfold','split','splitrole','set','settype','partition','cohort','subset','dataset','evaluation','evalsplit','evaluationfold','foldid','splitname','evalset') if k in d];
        # No inferential or waveform access for M3; retain original frozen reference cells verbatim.
        if not any(v in ('m3','m3xresnet1d101','m3xresnet1d','xresnet1d101') for v in models):continue
        if not any(v in ('10','100','fold10','ptbfold10','ptbxlfold10','test','internaltest','testfold10','fold10test','ptbtest','ptbxltest','sourcetest','ptbxlsourcetest','ptbxltestfold10') for v in folds):continue
        if any(v in ('train','calibration','val','validation','fold9','9','90') for v in folds):continue
        out.append(r)
    req(out,'M3_FOLD10_REFERENCE_NOT_IDENTIFIED actual='+str(list(rows[0])));log('T11D_M3_REFERENCE_ROWS',len(out));return out

def sources_from_archive(root):
    p=root/f'cache/T04/upstream/ecg_ptbxl_benchmarking_{COMMIT}.zip';receipt=root/'cache/T04/upstream/ecg_ptbxl_benchmarking/T04_ARCHIVE_SHA256.txt';digest=sha(p);req(p.stat().st_size==40747589 and digest in receipt.read_text(encoding='utf-8-sig').lower(),'ARCHIVE_RECEIPT');sources={}
    with zipfile.ZipFile(p) as z:
        for name in ('inception1d.py','resnet1d.py','basic_conv1d.py'):
            entries=[i for i in z.infolist() if i.filename.endswith('/code/models/'+name) or i.filename=='code/models/'+name];req(len(entries)==1 and entries[0].file_size<200000,'ARCHIVE_MEMBER '+name);sources[name]=z.read(entries[0]).decode('utf-8-sig')
    return sources,digest,p,receipt

def valid_scaler(p,kind):
    sc=js(p);m=np.asarray(sc['mean']);sd=np.asarray(sc['sd']);req(m.shape==sd.shape==(12,) and np.isfinite(m).all() and np.isfinite(sd).all() and np.all(sd>0),'SCALER_VALUES '+str(p));req((sc.get('fit_split')=='train' and sc.get('n_records')==7064) if kind=='CPSC' else sc.get('fit_folds')==list(range(1,9)),'SCALER_SCOPE '+kind);return sc

def run(root):
    import torch,yaml
    raw=(root.parent/'Shared_Data/raw').resolve();out=root/'outputs/T11D';report=root/'reports/NCHU_5090_A03-T11D_REPORT.md';req(root.name==PROJECT and raw.is_dir(),'ROOT');req(out.parent.resolve()==out.parent.absolute() and report.parent.resolve()==report.parent.absolute(),'OUTPUT_PARENT_ALIAS');req(out.parent.is_dir() and report.parent.is_dir(),'OUTPUT_PARENT_MISSING');refuse_existing(out,report)
    cfg=yaml.safe_load((root/'configs/t11d.yaml').read_text());req(cfg=={'cpsc_bootstrap_seed':20261130,'ptb_bootstrap_seed':20261120,'bootstrap':2000,'batch_size':64,'source_test_authorized':True,'target_test_authorized':False},'CONFIG_DRIFT');snapshot={}
    for rel,digest in PINS.items():req(sha(root/rel)==digest,'PIN_MISMATCH '+rel);snapshot[rel]=digest;log('T11D_PIN_PASS',rel,digest)
    for _,(rel,digest) in WEIGHTS.items():req(sha(root/rel)==digest,'WEIGHTS_PIN '+rel);snapshot[rel]=digest
    # Verify only source files listed in frozen manifests. Do not open target score files or target split files.
    required=[('outputs/T11B/MANIFEST.sha256','outputs/T11B/split_cpsc.csv'),('models/T11B/MANIFEST.sha256','models/T11B/cpsc_scaler.json'),('models/T11B/MANIFEST.sha256','models/T11B/model_card.json'),('models/T11C/MANIFEST.sha256','models/T11C/model_card_m4.json'),('models/T11C/MANIFEST.sha256','models/T11C/model_card_m5.json'),('outputs/T11C/FREEZE_PRE_T12.txt','models/T04/fold18_scaler.json'),('outputs/T03/MANIFEST.sha256','outputs/T03/ptbxl_labels.csv'),('outputs/T07/MANIFEST.sha256','outputs/T07/labels_cinc_cpsc_2018.csv'),('outputs/T07/MANIFEST.sha256','outputs/T07/labels_cinc_cpsc_2018_extra.csv'),('outputs/T04/MANIFEST.sha256','outputs/T04/ptb_fold_metrics.csv')]
    for receipt,rel in required:snapshot[rel]=member(root,receipt,rel);snapshot[receipt]=sha(root/receipt)
    old=yaml.safe_load((root/'configs/t04_models.yaml').read_text(encoding='utf-8-sig'));req(old['benchmark_commit']==COMMIT and old['bootstraps']==2000 and old['bootstrap_unit']=='patient_id' and old['seed']==20261120 and old['single_test_fold']==10,'T04_CONFIG');log('T11D_PTB_BOOTSTRAP_SEED=20261120 UNIT=patient_id (T04 configured seed)')
    card=js(root/'models/T11B/model_card.json');req(card['weights_sha256']==WEIGHTS['M3-CPSC'][1] and float(card['threshold_logit'])==TH and int(card['internal_test_n'])==886,'CPSC_CARD');sc={'CPSC':valid_scaler(root/'models/T11B/cpsc_scaler.json','CPSC'),'PTBXL':valid_scaler(root/'models/T04/fold18_scaler.json','PTBXL')}
    from t04_model import seed_all,import_upstream_xresnet
    from t04_signal import apply_scaler
    from t04_common import checked_lead_order
    from t07b_common import canonical_digital_hash
    from t11c_arch import new_model,reference,independent_counts,verify_port
    sources,archive_hash,archive,receipt=sources_from_archive(root);snapshot[str(archive)]=archive_hash;snapshot[str(receipt)]=sha(receipt);params=[];models={}
    req(torch.cuda.is_available(),'CUDA_MISSING');seed_all(20261120);torch.use_deterministic_algorithms(True);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    for name in WEIGHTS:
        rel,digest=WEIGHTS[name];m=import_upstream_xresnet(root/'cache/T04/upstream/ecg_ptbxl_benchmarking') if name=='M3-CPSC' else new_model(name);count=sum(p.numel() for p in m.parameters())
        if name=='M3-CPSC':req(count==1806722,'CPSC_PARAMS')
        else:
            verify_port(sources,name);ref=reference(sources,name);nref=sum(p.numel() for p in ref.parameters());nformula=independent_counts()[name];req(count==nref==nformula,'PARAM_COUNT '+name);card=js(root/f'models/T11C/model_card_{name.lower()}.json');req(card['weights_sha256']==digest and card['params']==count and card['benchmark_archive_sha256']==archive_hash and card['scaler_sha256']==snapshot['models/T04/fold18_scaler.json'],'MODEL_CARD '+name);params.append(dict(model=name,port_count=count,upstream_count=nref,analytical_count=nformula,archive_sha256=archive_hash,commit=COMMIT,status='PASS'));del ref
        m.load_state_dict(torch.load(root/rel,map_location='cpu',weights_only=True),strict=True);m.cuda().eval()
        with torch.inference_mode():z=m(torch.zeros(2,12,5000,device='cuda'));req(z.shape==(2,2) and torch.isfinite(z).all().item(),'CUDA_SMOKE '+name)
        models[name]=m;log('T11D_MODEL_READY',name,count)
    refrows=reference_rows(root/'outputs/T04/ptb_fold_metrics.csv');c,t,allowed,db=source_rows(root,raw);snapshot[str(db)]=sha(db)
    for s,rr in [('CPSC',c),('PTBXL',t)]:
        y=np.array([[r['y_af'],r['y_afl']] for r in rr]);req(len(np.unique(y[:,0]))==2 and (s=='CPSC' or len(np.unique(y[:,1]))==2),'SOURCE_LABEL_CLASSES '+s)
    for rel,h in snapshot.items():req(sha(root/rel)==h,'PREFLIGHT_DRIFT '+rel)
    log('T11D_PREFLIGHT_PASS TARGET_TEST_OPENED=NO SOURCE_TEST_WAVEFORMS_READ=0')
    begin_once(out,report,dict(utc=utc(),scope='CPSC internal_test + PTBXL fold10 only',target_test_opened=False,source_test_opened=True,counts={'CPSC':886,'PTBXL':2198},source_ids_sha256=__import__('hashlib').sha256('\n'.join(s+':'+r for s,r in sorted(allowed)).encode()).hexdigest(),frozen_inputs=snapshot))
    log('T11D_SOURCE_TEST_OPENED=YES TARGET_TEST_OPENED=NO ONE_TIME_RECEIPT=CREATED')
    csv_write(out/'param_check.csv',params)
    def score(rr,names,kind):
        results={n:[] for n in names};records=[]
        for i in range(0,len(rr),64):
            batch=rr[i:i+64];xs=[]
            for r in batch:
                x=read_wave(raw,r,allowed,checked_lead_order,canonical_digital_hash);z,_=apply_scaler(x,sc[kind]['mean'],sc[kind]['sd']);req(z.shape==(12,5000) and z.dtype==np.float32 and np.isfinite(z).all(),'SCALED_TENSOR');xs.append(z)
            tensor=torch.from_numpy(np.stack(xs)).cuda()
            with torch.inference_mode():
                for n in names:
                    a=models[n](tensor).cpu().numpy();req(a.shape==(len(batch),2) and np.isfinite(a).all(),'SCORES '+n);results[n].append(a)
            if i%512==0:log('T11D_SOURCE_PROGRESS',kind,min(i+64,len(rr)),len(rr))
        preds={n:np.concatenate(results[n]).astype(float) for n in names}
        for i,r in enumerate(rr):
            req((kind,r['record_id']) in allowed and r['source']==kind,'SCORE_SCOPE');row=dict(record_id=r['record_id'],source=kind,split=r['split'],patient_id=r.get('patient_id',''),y_AF=r['y_af'],y_AFLT=r['y_afl']);row.update({n+'_'+k:float(preds[n][i,j]) for n in names for j,k in enumerate(('AF_logit','AFLT_logit'))});records.append(row)
        req(len(records)==len(rr) and len({r['record_id'] for r in records})==len(rr),'SCORE_ID_SET');csv_write(out/f'{kind.lower()}_source_predictions.csv',records);return np.array([[r['y_af'],r['y_afl']] for r in rr]),preds
    y,z=score(c,['M3-CPSC'],'CPSC');cr=analyze(y,z,'CPSC',threshold=TH,B=2000,seed=20261130,progress=lambda a,b:log('T11D_BOOTSTRAP CPSC',a,b));csv_write(out/'m3cpsc_internal_test.csv',cr)
    y,z=score(t,['M4','M5'],'PTBXL');pr=analyze(y,z,'PTBXL',patients=[r['patient_id'] for r in t],B=2000,seed=20261120,progress=lambda a,b:log('T11D_BOOTSTRAP PTBXL',a,b));
    for r in refrows:
        # Retain each original M3 reference row as JSON, not recomputed estimates.
        pr.append(dict(model='M3',source='PTBXL',metric='FROZEN_REFERENCE_ROW',estimate='',ci_low='',ci_high='',n_records='',n_patients='',bootstrap_unit='',bootstrap_seed='',bootstrap_valid='',bootstrap_invalid='',threshold_logit='',provenance='outputs/T04/ptb_fold_metrics.csv',reference_row_json=json.dumps(r,sort_keys=True,ensure_ascii=False)))
    csv_write(out/'m4m5_fold10.csv',pr)
    csv_write(out/'m3_ptb_fold10_frozen_reference.csv',refrows)
    for rel,h in snapshot.items():req(sha(root/rel)==h,'FROZEN_DRIFT '+rel)
    log('T11D_FROZEN_UNCHANGED=YES')
    mf=out/'MANIFEST.sha256';mf.write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(out.iterdir()) if p.is_file() and p!=mf),encoding='utf-8');digest=sha(mf)
    with report.open('x',encoding='utf-8') as f:
        f.write('# T11D source-domain test reports\n\n'+f'UTC: {utc()}\n\nCPSC internal test: 886; PTB-XL fold 10: 2,198. No target test files or waveforms read. M3 PTB-XL is a frozen reference only. No training or scaler fitting.\n\nCPSC record bootstrap seed 20261130; PTB-XL patient-cluster bootstrap seed 20261120 (T04 configured seed), 2,000 replicates, percentile CI. Calibration intercept and slope jointly fit on raw logit via N1. M3 reference cells retained verbatim as JSON.\n\n'+json.dumps(cr+pr+params,indent=2)+'\n\nManifest SHA-256: '+digest+'\n')
    log('T11D_MANIFEST_SHA256',digest);log('T11D_PASS CPSC_TEST_SCORED=886 PTBXL_TEST_SCORED_PER_MODEL=2198 M3_RESCORED=NO TARGET_TEST_OPENED=NO FROZEN_UNCHANGED=YES')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--project-root',required=True);a=ap.parse_args();root=Path(a.project_root).resolve()
    try:run(root)
    except Exception:
        traceback.print_exc();log('T11D_FAIL TARGET_TEST_OPENED=NO SOURCE_TEST_RECEIPT_EXISTS='+str((root/'outputs/T11D/SOURCE_TEST_OPENED.json').exists())+' PARTIAL_OUTPUT_PRESERVED=YES');sys.exit(2)
