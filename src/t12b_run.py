"""T12B authorized secondary scoring and saved-score analysis only."""
import argparse,json,sys,traceback,shutil
from pathlib import Path
import numpy as np
from scipy.special import expit
from t12a_guard import sha,read,unique,verify_manifest,verify_receipt,check_snapshot,new_file,csv_blob,entries,log
from t12b_analysis import req,COHORTS,MODELS,EXTRA,COL,arrays,secondary,decompose,pooling
from t12b_scope import Scope,refuse,freeze,open_once
from t12a_run import PINS as APINS,SOURCE_PINS,WPINS,WEIGHTS,scaler,FREEZE
CFG={'project_id':'NCHU_5090_A03','task_id':'T12B','authorized_secondary_cohorts':list(COHORTS),'models':list(EXTRA),'bootstrap':2000,'bootstrap_seed':20261120,'batch_size':64,'mimic_waveform_access':False}
N={'LSAS':(4895,4895),'SPH':(12253,12256),'GEORGIA':(5017,5021),'MIMIC':(80634,80636)}
PINS={**APINS,'outputs/T04':'0df8f107f572e215fc89e52f49865166d1009deb1ba223c19e80bb92ebe87edb','outputs/T05':None,'outputs/T08':'e487cbd3616b2b5c5892bfb6481790cd817986780355cb4470dd3d429f763a97','outputs/T09':'519a53d8e391d0b5a45ebaec72a72cd7779974938441201b90007a42c0985cc9','outputs/T12A':'fe7dc3f1d7ea24f513b050daad1c9e3dc72c519d58a774786815b9edd00d4860','outputs/T07b':'8bbba3c5b8be9c5dab78ab247110a971839529e4164549f9503bdf3e9e1c154d'}
MORE_PINS={'src/t08_extension.py':'7f8309ecec9abb63757e42fa1ef8fa95d7ff82c7f1d5404c1350e68a8f7ebb2e','src/t09_pool.py':'3cfc4c370e1d84b76b4c249189284bb7c691bc9ba73f19d68aaac681986b069a','src/t09_common.py':'1a3b033f20571ed29abe450196a7d939dd30e856d720e38a7e0398712ccfa50c','src/t12a_guard.py':'593ac4308a89c392363a8e5d4aa3b7d8d4f510c208253a963259a6a2dc4937d9','src/t12a_run.py':'3e16f7365591750e8f4407006eeefce4efd3b316d6874be62a88388bee869fe2','src/t12a_analysis.py':'6e62bc6f361e013c90cebe92e19d6a3148820e80762fc93f2da19084152c2012','src/t07b_common.py':'ffc467a5b0f77445a3b3bb7ad73c591e9f67df7257fff3128b9f0159696ae455'}

def metadata(root,raw,t08):
    from t05_common import verify_score_partition
    from t09_common import load_splits
    cal={};test={};forbidden={};full,_=t08.load_metadata(root,raw)
    a,b=verify_score_partition(root)
    def ls(m,role):return {k:dict(r,category=r['category_v2'],y_AF=r['af_rule_AF'],y_ALL=r['af_rule_AFAFL'],split=role) for k,r in m.items()}
    cal['LSAS'],test['LSAS']=ls(a,'calibration'),ls(b,'test');allls=unique(read(root/'outputs/T04/a4_split_manifest.csv','record_id split_a4'),'record_id');forbidden['LSAS']=set(allls)-set(test['LSAS'])
    for co in ('SPH','GEORGIA'):
        parts=load_splits(root,co);m=unique(full[co],'record_id');cal[co]=parts['calibration'];test[co]={}
        for rid,r in parts['test'].items():
            req(rid in m and all(str(m[rid][k])==str(r[k]) for k in ('category','y_AF','y_ALL','afl')),'METADATA_LABEL_DRIFT '+co+' '+rid);test[co][rid]={**m[rid],**r}
        forbidden[co]=set(m)-set(test[co]);req(set(cal[co])<=forbidden[co],'SPLIT_OVERLAP')
    mm=unique(read(root/'outputs/T11A/split_mimic.csv','subject_id category y_AF y_ALL split'),'subject_id');cal['MIMIC']={k:v for k,v in mm.items() if v['split']=='calibration'};test['MIMIC']={k:v for k,v in mm.items() if v['split']=='test'};req(len(mm)==161270,'MIMIC_SPLIT_N')
    for co in N:
        req((len(cal[co]),len(test[co]))==N[co] and not set(cal[co])&set(test[co]),'SPLIT_COUNT '+co)
        for r in list(cal[co].values())+list(test[co].values()):
            a,l=int(r['y_AF']),int(r['y_ALL']);req((a,l,r['category']) in ((0,0,'neither'),(1,1,'AF_only'),(0,1,'AFL_only'),(1,1,'both')),'CATEGORY_IDENTITY '+co)
    return cal,test,forbidden

def score_file(p,meta,models):
    d=unique(read(p,'record_id category_v2 '+' '.join(COL[m]+'_'+k for m in models for k in ('logit','probability'))),'record_id');arrays(meta,d,models);return d

def frozen_scores(root,cal,test):
    c={};t={}
    for co in N:
        tag=co.lower();basecal={'LSAS':'T04','MIMIC':'T11A'}.get(co,'T08');basetest={'LSAS':'T05','MIMIC':'T12A'}.get(co,'T09');c[co]=score_file(root/f'outputs/{basecal}/scores_{tag}_calibration.csv',cal[co],('M3',));t[co]=score_file(root/f'outputs/{basetest}/scores_{tag}_test.csv',test[co],('M3',))
        if co!='MIMIC':
            for m in EXTRA:
                folder='T11B' if m=='M3-CPSC' else 'T11C';suffix='m3cpsc' if m=='M3-CPSC' else m.lower();d=score_file(root/f'outputs/{folder}/scores_{tag}_calibration_{suffix}.csv',cal[co],(m,))
                for rid,r in d.items():c[co][rid].update({k:v for k,v in r.items() if k.startswith(COL[m]+'_')})
            arrays(cal[co],c[co])
    return c,t

def frozen_summary(root):
    out=[]
    def rr(co,m,e,lo,hi,v,source,status):
        req(np.isfinite([float(e),float(lo),float(hi),float(v)]).all() and float(v)>=0 and float(lo)<=float(hi),'FROZEN_ENDPOINT');return dict(cohort=co,model=m,E=e,CI_low_95=lo,CI_high_95=hi,variance=v,status=status,source=source)
    # Frozen A5 M1–M3. M1/M2 bootstrap variances not exported by T05/T09; never invent them.
    from t09_pool import E_row
    for co in COHORTS:
        base='T05' if co=='LSAS' else 'T09';prefix='' if co=='LSAS' else co.lower()+'_';p=root/f'outputs/{base}/{prefix}primary_endpoint.csv';q=root/f'outputs/{base}/{prefix}secondary_models_endpoint.csv'
        for m in ('M3','M1','M2'):
            source=p if m=='M3' else q;rows=read(source,'model metric point_estimate ci_low_95 ci_high_95');sel=[r for r in rows if r['model']==m and r['metric']==m+'.E'];req(len(sel)==1,'FROZEN_E_ROW '+co+' '+m);r=sel[0];v=E_row(root,co)['variance'] if m=='M3' else 0.;z=rr(co,m,r['point_estimate'],r['ci_low_95'],r['ci_high_95'],v,source.relative_to(root).as_posix(),'FROZEN_PRIMARY' if m=='M3' else 'FROZEN_SECONDARY');z['variance']=v if m=='M3' else 'NA';out.append(z)
    p=root/'outputs/T12A/h3_result.csv';d=unique(read(p,'model E_test V_test E_test_CI_low_95 E_test_CI_high_95'),'model');req(set(d)==set(('M1','M2',*MODELS)),'MIMIC_H3_MODELS')
    for m in ('M3','M1','M2',*EXTRA):
        r=d[m];out.append(rr('MIMIC',m,r['E_test'],r['E_test_CI_low_95'],r['E_test_CI_high_95'],r['V_test'],p.relative_to(root).as_posix(),'FROZEN_MIMIC_NOT_POOLED'))
    p=root/'outputs/T09/h2_pooled.csv';r=read(p,'pooled_E ci_low_95 ci_high_95');req(len(r)==1,'H2_ROWS');r=r[0];z=rr('POOLED_LSAS_SPH_GEORGIA','M3',r['pooled_E'],r['ci_low_95'],r['ci_high_95'],0.,p.relative_to(root).as_posix(),'FROZEN_H2');z['variance']='NA';out.append(z);return out

def analyze_saved(root,cal,test,cs,ts,summary_frozen,B=2000):
    out=root/'outputs/T12B';ep=[];bt=[];pr=[];reps=[];aud=[];decomp=[];summary=list(summary_frozen)
    for co in COHORTS:
        d=score_file(out/f'scores_{co.lower()}_test_secondary.csv',test[co],EXTRA);merged={rid:{**ts[co][rid],**{k:v for k,v in r.items() if k not in ('record_id','category_v2')}} for rid,r in d.items()};a=arrays(cal[co],cs[co]);b=arrays(test[co],merged);x,y,z,w,u=secondary(co,a,b,B);ep+=x;bt+=y;pr+=z;reps+=w;aud.append(u)
    for co in N:decomp+=decompose(co,arrays(cal[co],cs[co],('M3',)),arrays(test[co],ts[co],('M3',)))
    pooled=pooling(pr)
    for r in pr:summary.append(dict(cohort=r['cohort'],model=r['model'],E=r['E'],CI_low_95=r['ci_low_95'],CI_high_95=r['ci_high_95'],variance=r['variance'],status='SECONDARY',source='secondary_endpoints.csv'))
    for r in pooled:summary.append(dict(cohort='POOLED_LSAS_SPH_GEORGIA',model=r['model'],E=r['pooled_E'],CI_low_95=r['ci_low_95'],CI_high_95=r['ci_high_95'],variance='NA',status='SECONDARY',source='pooled_secondary.csv'))
    return {k:csv_blob(v) for k,v in {'secondary_endpoints.csv':ep,'between_model_secondary.csv':bt,'pooled_secondary.csv':pooled,'summary_all_models.csv':summary,'decomposition_exploratory.csv':decomp,'secondary_bootstrap_E.csv':reps,'secondary_variances.csv':pr,'n1_fit_audit.csv':aud}.items()}

def run(root):
    import torch,yaml,t08_extension as t08
    from t04_model import seed_all,import_upstream_xresnet
    from t04_signal import apply_scaler
    from t11c_arch import new_model
    from t05_common import WEIGHT_HASHES
    out=root/'outputs/T12B';report=root/'reports/NCHU_5090_A03-T12B_REPORT.md';req(root.name==CFG['project_id'],'PROJECT');refuse(out,report);req(out.parent.resolve()==out.parent.absolute() and report.parent.resolve()==report.parent.absolute(),'OUTPUT_ALIAS');req(yaml.safe_load((root/'configs/t12b.yaml').read_text())==CFG,'CONFIG')
    snap={}
    for folder,pin in PINS.items():snap.update(verify_manifest(root,root/folder,pin))
    req(entries(root/'models/T04/MANIFEST.sha256')==WEIGHT_HASHES,'T04_WEIGHT_MANIFEST');p=root/'outputs/T11C/FREEZE_PRE_T12.txt';req(sha(p)==FREEZE,'PRE_FREEZE_PIN');snap.update(verify_receipt(root,p));snap[p.relative_to(root).as_posix()]=FREEZE
    for rel,h in {**SOURCE_PINS,**MORE_PINS}.items():req(sha(root/rel)==h,'SOURCE_PIN '+rel);snap[rel]=h
    # T08 gate verifies earlier manifests and pinned preprocessing dependencies; no waveform reads.
    cfg=yaml.safe_load((root/'configs/t08_extension.yaml').read_text());t08.gate(root,cfg)
    for rel,h in cfg['frozen_source_hashes'].items():snap[rel]=h
    for folder in ('outputs/T01','outputs/T02','outputs/T03','outputs/T06','outputs/T07'):snap.update(verify_manifest(root,root/folder))
    for p in sorted(list((root/'src').glob('t12b_*.py'))+list((root/'tests').glob('test_t12b_*.py'))+[root/'configs/t12b.yaml',root/'configs/t08_extension.yaml']):snap[p.relative_to(root).as_posix()]=sha(p)
    raw=(root.parent/'Shared_Data/raw').resolve(strict=True);req(raw.parent.name=='Shared_Data' and raw.name=='raw','RAW_ROOT');cal,test,forbidden=metadata(root,raw,t08);cs,ts=frozen_scores(root,cal,test);fs=frozen_summary(root)
    scope=Scope(raw,{co:test[co] for co in COHORTS},forbidden,out/'TEST_OPENED.flag',t08)
    for co in COHORTS:
        for r in test[co].values():scope.path(co,r)
        log('T12B_SCOPE',co,len(cal[co]),len(test[co]))
    req(shutil.disk_usage(out.parent).free>=500_000_000,'DISK_SPACE');sc=scaler(root/'models/T04/fold18_scaler.json');cp=scaler(root/'models/T11B/cpsc_scaler.json',True);req(torch.cuda.is_available(),'CUDA');seed_all(20261120);torch.use_deterministic_algorithms(True);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False;models={}
    for m in EXTRA:
        p=root/WEIGHTS[m];req(sha(p)==WPINS[m],'WEIGHT_PIN '+m);mod=import_upstream_xresnet(root/'cache/T04/upstream/ecg_ptbxl_benchmarking') if m=='M3-CPSC' else new_model(m);n=sum(q.numel() for q in mod.parameters());req(n=={'M3-CPSC':1806722,'M4':474370,'M5':440066}[m],'PARAM_COUNT');mod.load_state_dict(torch.load(p,map_location='cpu',weights_only=True),strict=True);mod.cuda().eval()
        with torch.inference_mode():z=mod(torch.zeros(2,12,5000,device='cuda'));req(z.shape==(2,2) and torch.isfinite(z).all().item(),'MODEL_SMOKE '+m)
        models[m]=mod;log('T12B_MODEL_READY',m,n)
    for d in (sc,cp):a,_=apply_scaler(np.random.default_rng(20261120).normal(0,.1,(5000,12)).astype(np.float32),d['mean'],d['sd']);req(a.shape==(12,5000) and a.dtype==np.float32 and np.isfinite(a).all(),'SCALER_SMOKE')
    # Fit real calibration only as a numerical preflight (no test inference).
    from t11c_fit import fit
    for co in COHORTS:
        a,l,s=arrays(cal[co],cs[co]);
        for m in MODELS:
            for y in (a,l):fit(s[m],y)
    check_snapshot(root,snap);log('T12B_PREFLIGHT_PASS TEST_WAVEFORMS_READ=0 MIMIC_WAVEFORM_ACCESS=NO');fh=freeze(out,report,snap,{co:test[co] for co in COHORTS});log('T12B_FREEZE_RECEIPT_SHA256',fh);open_once(out,fh);log('T12B_TEST_OPENED=YES COHORTS=LSAS,SPH,GEORGIA MIMIC_WAVEFORM_ACCESS=NO')
    saved={};parts=out/'score_parts';parts.mkdir()
    for co in COHORTS:
        rs=[test[co][rid] for rid in sorted(test[co])];rows=[];folder=parts/co.lower();folder.mkdir()
        for i in range(0,len(rs),64):
            batch=rs[i:i+64];xt=[];xc=[]
            for r in batch:
                x=scope.read(co,r)
                for d,ls in ((sc,xt),(cp,xc)):
                    a,_=apply_scaler(x,d['mean'],d['sd']);req(a.shape==(12,5000) and a.dtype==np.float32 and np.isfinite(a).all(),'SCALED_TENSOR');ls.append(a)
            with torch.inference_mode():
                a=torch.from_numpy(np.stack(xt)).cuda();b=torch.from_numpy(np.stack(xc)).cuda();zz={m:mod(b if m=='M3-CPSC' else a).cpu().numpy() for m,mod in models.items()}
            rr=[]
            for j,r in enumerate(batch):
                row=dict(record_id=r['record_id'],category_v2=r['category'])
                for m,z in zz.items():
                    req(z.shape==(len(batch),2) and np.isfinite(z).all(),'MODEL_OUTPUT '+m);v=float(z[j,0]);row[COL[m]+'_logit']=f'{v:.10f}';row[COL[m]+'_probability']=f'{float(expit(v)):.10f}'
                rr.append(row)
            rows.extend(rr);new_file(folder/f'part_{i:06d}.csv',csv_blob(rr))
            if i%1024==0 or i+64>=len(rs):log('T12B_SCORE_PROGRESS',co,min(i+64,len(rs)),len(rs))
        p=out/f'scores_{co.lower()}_test_secondary.csv';new_file(p,csv_blob(rows));score_file(p,test[co],EXTRA);saved[p]=sha(p);log('T12B_SCORE_PASS',co,len(rows),saved[p])
    req(scope.seen=={(co,k) for co in COHORTS for k in test[co]},'READ_SCOPE');del scope,models;torch.cuda.empty_cache();log('T12B_SAVED_SCORES_ONLY=YES')
    first=None
    for j in (1,2):
        req(all(sha(p)==h for p,h in saved.items()),'SAVED_SCORE_DRIFT');check_snapshot(root,snap);cs,ts=frozen_scores(root,cal,test);blobs=analyze_saved(root,cal,test,cs,ts,frozen_summary(root))
        if j==1:
            first=blobs
            for k,v in sorted(blobs.items()):new_file(out/k,v)
        else:req(blobs==first and all((out/k).read_bytes()==v for k,v in blobs.items()),'ANALYSIS_NOT_IDENTICAL')
        log('T12B_ANALYSIS_RUN_PASS',j)
    check_snapshot(root,snap);req(sha(out/'FREEZE_RECEIPT.txt')==fh and all(sha(p)==h for p,h in saved.items()),'FINAL_DRIFT');p=out/'MANIFEST.sha256';new_file(p,''.join(f'{sha(q)}  {q.relative_to(out).as_posix()}\n' for q in sorted(out.rglob('*')) if q.is_file()).encode());mh=sha(p)
    new_file(report,('# T12B report\n\nPrespecified secondary tests only. LSAS/SPH/Georgia were previously opened for M1–M3; MIMIC results were read from frozen scores and H3 CSV only. No MIMIC waveform access. T08/LSAS readers used only for authorized test IDs with internal role alias. Bootstrap uses common paired cal/test draws within cohort, seed 20261120, N1 fits. DL pooling excludes MIMIC. Decomposition rows EXPLORATORY.\n\nFREEZE_RECEIPT SHA256: '+fh+'\nMANIFEST SHA256: '+mh+'\n\n'+(out/'summary_all_models.csv').read_text()).encode());log('T12B_MANIFEST_SHA256',mh);log('T12B_PASS SCORED_LSAS=4895 SCORED_SPH=12256 SCORED_GEORGIA=5021 MODELS=3 MIMIC_WAVEFORM_ACCESS=NO FROZEN_UNCHANGED=YES ANALYSIS_IDENTICAL=YES')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',required=True);a=p.parse_args();root=Path(a.project_root).resolve()
    try:run(root)
    except Exception:traceback.print_exc();log('T12B_FAIL TEST_OPENED_FLAG_EXISTS='+str((root/'outputs/T12B/TEST_OPENED.flag').exists())+' PARTIAL_OUTPUT_PRESERVED=YES NO_REOPEN');sys.exit(2)
