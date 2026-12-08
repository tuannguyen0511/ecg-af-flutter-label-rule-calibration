"""T13 sequential gate; aggregate report; fail-closed run, no retry."""
import argparse,ast,csv,hashlib,io,json,os,sys,traceback,types,platform
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.metrics import roc_auc_score
from t13_io import *
from t13_features import extract
from t13_stats import fit,predict,oof,youden,auc_ci,proportions,SEED,B
COLS=['f'+str(i) for i in range(1,7)]
DEV_COLS=['record_id','patient_id','fold','y']+COLS+['qrs_lead','n_beats','nonfinite_counts','fail_reason','p_oof','p_oof_rr','p_oof_spectral']
LSAS_COLS=['record_id','group','batch']+COLS+['p_afl','class','fail_reason']
CFG={'task':'T13','status':'EXPLORATORY','fs':500,'n_samples':5000,'folds':list(range(1,10)),'gate_auc':.80,'bootstrap':2000,'seed':20261130,'features':COLS,'bandpass_hz':[.5,40],'filter_order':3,'fiducial_radius_samples':30,'pre_samples':50,'post_max_samples':225,'post_rr_fraction':.70,'blend_samples':10,'nfft':16384,'spectral_band_hz':[3,12],'concentration_halfwidth_hz':.5,'max_nonfinite_fraction':.05,'positive':'AFL','fit':'unpenalized_LBFGS_max_iter_10000','stage2_refit':False}

def blob(x):return (json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
def cblob(rows,cols):
    b=io.StringIO(newline='');w=csv.DictWriter(b,fieldnames=cols,extrasaction='ignore',lineterminator='\n');w.writeheader();w.writerows(rows);return b.getvalue().encode()
def once(p,b):
    with p.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
def write_json(p,x):once(p,blob(x))
def verify_snap(snap):req(all(sha(p)==v for p,v in snap.items()),'FROZEN_INPUT_DRIFT')
def manifest(out):
    files=sorted(p for p in out.iterdir() if p.is_file() and p.name!='MANIFEST.sha256');req(len(files)>0,'EMPTY_OUTPUT');data=''.join(f'{sha(p)}  {p.name}\n' for p in files).encode();once(out/'MANIFEST.sha256',data);return sha(out/'MANIFEST.sha256')

def group_function(root,snap):
    # Execute the exact pinned group_for and batch function definitions, not the
    # renderer module's top-level imports. No image library, private file or key.
    p=root/'src/t10c0_preview.py';h='2ab5ceb1376c26a8b839a53c2d68b9b415edf20286b26890eb272919720c4925';req(sha(p)==h,'T10C0_SOURCE_PIN');snap[p]=h
    def getfn(path,name,env):
        tree=ast.parse(path.read_text(encoding='utf-8-sig'));nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name];req(len(nodes)==1,'SOURCE_FUNCTION_MISSING '+name);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),env);return env[name]
    batch=getfn(p,'batch',{'re':re,'req':req});return getfn(root/'src/t10c_stage.py','group_for',{'old':types.SimpleNamespace(batch=batch)})

def one(scope,rid,adapter,detector):
    flags={}
    try:
        a,counts=scope.load(rid,adapter);flags['nonfinite_counts']=','.join(map(str,counts));f,j,n=extract(a,counts,detector)
        return dict(zip(COLS,map(float,f)))|flags|dict(qrs_lead=LEADS[j],n_beats=n,fail_reason='')
    except FeatureFail as e:return flags|dict(fail_reason=str(e))

def collect(scope,adapter,detector,label):
    rr=[]
    for i,rid in enumerate(sorted(scope.allow),1):
        r=scope.allow[rid];v=one(scope,rid,adapter,detector);rr.append({k:z for k,z in r.items() if k!='rel'}|v)
        if i%100==0 or i==len(scope.allow):log('T13_FEATURE_PROGRESS',label,i,len(scope.allow),'FAIL='+str(sum(bool(x['fail_reason']) for x in rr)))
    return rr

def matrix(rr):
    v=[r for r in rr if not r['fail_reason']];return v,np.asarray([[r[c] for c in COLS] for r in v],dtype=float)
def failures(rr,key):
    return {g:dict(N=len(z),valid=sum(not r['fail_reason'] for r in z),fail=sum(bool(r['fail_reason']) for r in z),reasons=dict(Counter(r['fail_reason'] for r in z if r['fail_reason'])),filled_records=sum(any(int(c)>0 for c in r.get('nonfinite_counts','0').split(',')) for r in z if not r['fail_reason'])) for g in sorted(set(str(r[key]) for r in rr)) for z in [[r for r in rr if str(r[key])==g]]}

def stage2_gate(dev_auc,lock_path,lock_sha):
    req(np.isfinite(dev_auc),'GATE_AUC_NONFINITE')
    if dev_auc<.80:return False
    req(lock_path.is_file() and sha(lock_path)==lock_sha,'RULE_LOCK_MISSING_OR_CHANGED_BEFORE_LSAS');return True

def stage2(root,raw,snap,adapter,detector,dev_auc,lock_path,lock_sha,out,scopes):
    if not stage2_gate(dev_auc,lock_path,lock_sha):return None
    rule=json.loads(lock_path.read_text(encoding='utf-8'));req(rule['dev_auc']==dev_auc,'RULE_GATE_DRIFT');verify_snap(snap)
    gf=group_function(root,snap);base,allowed,forbid=lsas_scope(root,raw,snap,gf);scope=Scope(base,allowed,forbid,'.mat');scopes.append(scope);scope.preflight_paths()
    # First extract AF and G2, report external check BEFORE other groups.
    all_allowed=scope.allow;first={k:v for k,v in all_allowed.items() if v['group'] in ('AF','G2')}
    scope.allow=first;rr=collect(scope,adapter,detector,'LSAS_EXTERNAL');scope.allow=all_allowed
    def score(rows):
        v,x=matrix(rows)
        if len(v):
            p=predict(rule,x)
            for r,z in zip(v,p):r.update(p_afl=float(z),**{'class':'AFL-like' if z>=rule['threshold'] else 'AF-like'})
    score(rr);v=[r for r in rr if not r['fail_reason']];ext=auc_ci(np.asarray([r['group']=='G2' for r in v],dtype=int),[r['p_afl'] for r in v]);log('T13_EXTERNAL_AUC',json.dumps(ext,sort_keys=True));write_json(out/'external_check.json',ext)
    scope.allow={k:v for k,v in all_allowed.items() if k not in first};remaining=collect(scope,adapter,detector,'LSAS_APPLICATION');scope.allow=all_allowed;score(remaining);rr+=remaining;rr.sort(key=lambda r:r['record_id']);req(len(rr)==len(all_allowed) and len({r['record_id'] for r in rr})==len(rr),'LSAS_RESULT_COUNT');req(sha(lock_path)==lock_sha,'RULE_LOCK_DRIFT')
    gstats=failures(rr,'group');summ={};other={}
    for g in ('AF','G2','G3a','G3b','NEITHER'):
        v,x=matrix([r for r in rr if r['group']==g]);req(len(v)>0,'GROUP_NO_VALID_FEATURES '+g)
        q=np.percentile(x,[25,50,75],axis=0);summ[g]=gstats[g]|{'features_median_q1_q3':{c:[float(q[1,i]),float(q[0,i]),float(q[2,i])] for i,c in enumerate(COLS)}}|proportions([r['p_afl'] for r in v],rule['threshold'])
        if g in ('G3a','G3b'):
            z=[r for r in rr if r['group'] in ('AF',g) and not r['fail_reason']];other[g]=float(roc_auc_score([r['group']==g for r in z],[r['p_afl'] for r in z]))
    once(out/'lsas_features_scores.csv',cblob(rr,LSAS_COLS));once(out/'lsas_feature_flags.csv',cblob(rr,['record_id','qrs_lead','n_beats','nonfinite_counts','fail_reason']));write_json(out/'lsas_group_summary.json',{'external_check':ext,'groups':summ,'AF_vs_audit_AUROC':other});return {'external':ext,'groups':summ,'audit_auc':other}

def report_text(status,dev,rule,lsas,mh,scopes,error=None):
    da=dev.get('full',{}).get('auc');ea=lsas['external']['auc'] if lsas else None
    denied=sum(s.denied for s in scopes)
    line=f'{status} DEV_AUROC={da if da is not None else "NA"} EXT_AUROC={ea if ea is not None else "NA"} FORBIDDEN=0' if denied==0 else f'{status} DEV_AUROC={da if da is not None else "NA"} EXT_AUROC={ea if ea is not None else "NA"} FORBIDDEN_ATTEMPTS_BLOCKED={denied} FORBIDDEN=0'
    t=['# NCHU_5090_A03-T13 | Amendment A9 Path B','', 'EXPLORATORY. Model-free signal features followed by a fixed logistic rule. This is not a clinical diagnosis.','',f'Status: {status}',f'Forbidden waveform reads: 0; denied attempts: {denied}.',f'Allowed record read attempts (including deterministic rerun): {sum(s.reads for s in scopes)}.',f'Manifest SHA-256: {mh or "NA"}.','']
    if dev:
        t+=['## Stage 1: PTB-XL folds 1–9','',f'AF=1347, AFL=51, both excluded=15 before feature QC.','',f'Pooled OOF AUROC and patient bootstrap: `{json.dumps(dev.get("full",{}),sort_keys=True)}`',f'RR-only OOF AUROC: {dev.get("rr_auc")}; spectral-only OOF AUROC: {dev.get("spectral_auc")}.',f'Feature failures by class (0=AF; 1=AFL): `{json.dumps(dev.get("failures",{}),sort_keys=True)}`',f'Deterministic rerun: {dev.get("determinism", "NA")}.','']
    if rule:t+=['## Locked rule','',f'Feature order: {", ".join(COLS)}.',f'Training means: {rule["mean"]}.',f'Training SDs: {rule["sd"]}.',f'Coefficients (standardized): {rule["coefficients"]}; intercept: {rule["intercept"]}.',f'OOF Youden threshold: {rule["threshold"]}.',f'Rule code SHA-256: {rule["code_sha256"]}.','']
    if lsas:
        t+=['## Stage 2a: External check (AF vs G2 code)','',f'`{json.dumps(lsas["external"],sort_keys=True)}`','', '## Stage 2b: Application','', '| Group | N | Valid | Failed | AF-like n (%) [95% CI] | AFL-like n (%) [95% CI] |','|---|---:|---:|---:|---|---|']
        for g,z in lsas['groups'].items():
            def fmt(k):return f'{z["n_"+k]} ({100*z["p_"+k]:.2f}%) [{100*z["ci_"+k][0]:.2f}, {100*z["ci_"+k][1]:.2f}]'
            t.append(f'| {g} | {z["N"]} | {z["valid"]} | {z["fail"]} | {fmt("af_like")} | {fmt("afl_like")} |')
        t+=['','Proportions use feature-valid records; percentile record-bootstrap intervals (2,000 draws). Failures remain in N.','', '| Group | '+' | '.join(COLS)+' | Fail reasons |','|---|'+'---:|'*6+'---|']
        for g,z in lsas['groups'].items():t.append('| '+g+' | '+' | '.join(f'{m:.5g} [{a:.5g}, {b:.5g}]' for m,a,b in z['features_median_q1_q3'].values())+' | '+json.dumps(z['reasons'],sort_keys=True)+' |')
        t+=['',f'AF vs G3a and G3b AUROC: {lsas["audit_auc"]}.','AFL_only denotes code 164890007, not a verified diagnosis. No refit or threshold change was performed.','']
    else:t+=['## Stage 2','', 'Not completed. No inference concerning LSAS is justified.','']
    if error:t+=['Failure category: '+error,'']
    t+=['## Implementation and limits','', '10-s windows limit spectral and RR estimates. Flutter can have variable ventricular conduction. QRST template subtraction leaves residue. The development cohort contains only 51 flutter-coded records before feature QC. Missing values in used leads are handled only by the prescribed finite median rule; no feature imputation. Fold-specific standardization uses population SD. The deterministic repeat uses the first 20 feature-valid development records in sorted ID order. Windows use half-open sample intervals, floor the post-R duration, and linearly taper over 10 samples. Bootstrap intervals exclude single-class draws and report invalid counts. Path B is a proxy, not clinical adjudication. No clinician results, no model inference, and no forbidden waveform access.','',line,''];return '\n'.join(t),line

def run(root):
    out=root/'outputs/T13';rp=root/'reports/NCHU_5090_A03-T13_REPORT.md';req(root.name=='NCHU_5090_A03','PROJECT_ROOT');req(not out.exists() and not rp.exists(),'T13_ALREADY_STARTED_NO_RETRY')
    for p in (root/'src',root/'outputs',root/'reports',root/'configs',root/'tests'):req(p.is_dir() and p.resolve()==p.absolute(),'UNSAFE_PARENT')
    cfg=root/'configs/t13.yaml';req(json.loads(cfg.read_text())==CFG,'CONFIG_DRIFT');snap={cfg:sha(cfg)}
    for rel,h in PINS.items():p=safe(root,rel);req(sha(p)==h,'SOURCE_PIN '+rel);snap[p]=h
    sources=[root/'src'/n for n in ('t13_features.py','t13_io.py','t13_stats.py','t13_run.py')];snap.update({p:sha(p) for p in sources});testp=root/'tests/test_t13.py';snap[testp]=sha(testp)
    code_hash=hashlib.sha256(''.join(f'{p.name} {snap[p]}\n' for p in sources).encode()).hexdigest()
    import wfdb,sklearn,scipy
    import wfdb.processing
    import t04_signal
    req(Path(t04_signal.__file__).resolve()==root/'src/t04_signal.py','LOADER_IMPORT_PATH');adapter=PhysicalAdapter(t04_signal,wfdb)
    def detector(x):return wfdb.processing.xqrs_detect(sig=x,fs=500,verbose=False)
    raw=safe(root.parent,'Shared_Data/raw');req(raw.is_dir(),'RAW_ROOT');base,allowed,forbid=ptb_scope(root,raw,snap);scope=Scope(base,allowed,forbid,'.dat');scope.preflight_paths();scopes=[scope];log('T13_PREFLIGHT_PASS PTB_ALLOWED=1398 STAGE2_NOT_ACCESSED=YES',f'PYTHON={platform.python_version()} NUMPY={np.__version__} SCIPY={scipy.__version__} SKLEARN={sklearn.__version__} WFDB={wfdb.__version__}')
    out.mkdir();dev={};rule=None;lsas=None;status='T13_FAIL';error=None
    try:
        rr=collect(scope,adapter,detector,'PTBXL');req(len(rr)==1398,'DEVELOPMENT_COUNT');# deterministic first 20 feature-valid records in sorted ID order
        check=[];first=[r for r in rr if not r['fail_reason']][:20];req(len(first)==20,'INSUFFICIENT_VALID_RECORDS_FOR_REPEAT')
        for r in first:check.append({k:v for k,v in r.items() if k not in COLS+['qrs_lead','n_beats','nonfinite_counts','fail_reason']}|one(scope,r['record_id'],adapter,detector))
        req(cblob(first,DEV_COLS)==cblob(check,DEV_COLS),'FEATURE_RERUN_NOT_IDENTICAL');log('T13_FEATURE_DETERMINISM_PASS N=20 BYTE_IDENTICAL=YES VALID='+str(sum(not r['fail_reason'] for r in first)))
        v,x=matrix(rr);y=np.asarray([r['y'] for r in v]);fold=np.asarray([r['fold'] for r in v]);p,fold_fits=oof(x,y,fold);pr,fr=oof(x[:,:2],y,fold);ps,fs=oof(x[:,2:],y,fold)
        for r,z,a,b in zip(v,p,pr,ps):r.update(p_oof=float(z),p_oof_rr=float(a),p_oof_spectral=float(b))
        once(out/'ptbxl_features_oof.csv',cblob(rr,DEV_COLS));dev={'full':auc_ci(y,p,[r['patient_id'] for r in v]),'rr_auc':float(roc_auc_score(y,pr)),'spectral_auc':float(roc_auc_score(y,ps)),'failures':failures(rr,'y'),'determinism':'20/20 byte-identical'};write_json(out/'development_summary.json',dev);write_json(out/'development_fold_fits.json',{'full':fold_fits,'rr':fr,'spectral':fs});da=dev['full']['auc'];log('T13_DEVELOPMENT_AUC',json.dumps(dev,sort_keys=True));verify_snap(snap)
        if da<.80:
            status='T13_GATE_FAIL';log('T13_GATE_FAIL_NO_LSAS_ACCESS')
        else:
            rule=fit(x,y)|{'threshold':youden(y,p),'dev_auc':da,'features':COLS,'positive':'AFL','code_sha256':code_hash,'source_hashes':{p.relative_to(root).as_posix():h for p,h in snap.items() if p.is_relative_to(root) and p.suffix=='.py'}}
            lock=out/'rule_lock.json';write_json(lock,rule);lh=sha(lock);once(out/'rule_lock.sha256',(lh+'  rule_lock.json\n').encode());log('T13_RULE_LOCK_SHA256',lh)
            lsas=stage2(root,raw,snap,adapter,detector,da,lock,lh,out,scopes);req(lsas is not None and sha(lock)==lh,'LSAS_OR_LOCK_INCOMPLETE');status='T13_PASS'
        verify_snap(snap);req(all(s.denied==0 for s in scopes),'DENIED_ATTEMPT')
    except Exception as e:
        traceback.print_exc();status='T13_FAIL';error=type(e).__name__ # aggregate only
    write_json(out/'execution_receipt.json',{'status':status,'forbidden_waveform_reads':0,'denied_attempts':sum(s.denied for s in scopes),'allowed_read_attempts':sum(s.reads for s in scopes),'dependencies':{str(p):h for p,h in snap.items()},'lsas_started':len(scopes)>1,'code_sha256':code_hash})
    mh=manifest(out);log('T13_MANIFEST_SHA256',mh);txt,line=report_text(status,dev,rule,lsas,mh,scopes,error);once(rp,txt.encode());log(line);return 2 if status=='T13_FAIL' else 0

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--project-root',required=True);a=ap.parse_args()
    try:sys.exit(run(Path(a.project_root).resolve()))
    except Exception as e:
        traceback.print_exc();line='T13_FAIL DEV_AUROC=NA EXT_AUROC=NA FORBIDDEN=0'
        root=Path(a.project_root).resolve();rp=root/'reports/NCHU_5090_A03-T13_REPORT.md'
        if root.name=='NCHU_5090_A03' and rp.parent.is_dir() and rp.parent.resolve()==rp.parent.absolute() and not rp.exists():
            try:once(rp,('# T13 execution failure\n\nPreflight or execution aborted; inspect the log. No new scientific result is certified.\n\nFailure type: '+type(e).__name__+'\n\n'+line+'\n').encode())
            except Exception:traceback.print_exc()
        log(line);sys.exit(2)
