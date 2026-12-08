"""Authorized T12A, one-time MIMIC test evaluation. Never opens other target waveforms."""
import argparse,json,sys,traceback,shutil,re,os
from pathlib import Path
import numpy as np
from scipy.special import expit
from t12a_guard import *
from t12a_analysis import MODELS,COLS,RULE,score_join,analyze
PROJECT='NCHU_5090_A03'
PINS={'outputs/T11A':'78eb3227f682bc6ddb8545d4d8431e50c34c6e97baede64bf420079b4d0c5158','outputs/T11B':'90a1702721519d395819d32492707cbadcff2dc0d78275641f7ff6c38fa31a12','models/T11B':'00e9b5e866c88f5fcb45e7f2e72b4c208b6af476bbabfd1e32b6d7c0ab814fbd','outputs/T11C':'2851115576a9a4c1aafec009855da368e1334eadb91ff9db98580891ec999ead','models/T11C':'0f8710474a3ebf69d76c5d59b613f908e8fbe10655ffd3f38b131b268dc30cfd','outputs/T11D':'471ae7ec7c602ab55eedc58899d5593692ddf44b498fae2529e00106b656c78b','models/T04':None}
FREEZE='73765d7fe363d059d16a8c8b8985c53d2fda842c950b2c61313d915b64af7b86'
WEIGHTS={'M3':'models/T04/m3.pt','M4':'models/T11C/m4.pt','M5':'models/T11C/m5.pt','M3-CPSC':'models/T11B/m3cpsc.pt'}
WPINS={'M3':'e14d9a4de27f4a6dd0951e3e775af37e78274368142a9ca5a41cc8e52538cb73','M4':'6f7b21c74d22bf86da5a7a6fe4986c7dec8c455a4a8a972d290ff275b84f2862','M5':'01d4b56477d9c673ed2a341260571e6b02be37e24f3ae8b30b5f43d79bec58ad','M3-CPSC':'7790cc4a78dfbec2fc5e4dcdc67a6e2ee4d27a9d814812e05c5941e3a445b880'}
SOURCE_PINS={
'src/t04_model.py':'0951a3c8a381600a213c3f8650a0abc999b5220370ffaa30db83e5d058bcdf55',
'src/t04_signal.py':'1d6d17887919ed9454790fd85e5fccd2ce2134c660826a15668b120360f1c624',
'src/t04_xresnet1d.py':'a0d8b6cfa5e9e91b05ff0ecee1de724af50b3f245b0ac8dae27c39424d0053e5',
'src/t04_common.py':'386b1b9a94eabc35a3f96f8876afa19e5a6c51a7e67e4202c116f36db6985a63',
'src/t04_e1_support.py':'b6076a3dd8d05006ac7d5376e7817ee6dc03e47fe69d63ec2091bca552ed53ee',
'src/t11c_arch.py':'798e41604fb82c65afa158a35e3e95abe31dd1650e2bd5db7781de24970de00a',
'src/t11c_io.py':'4ccc8f6e2413921aaa7576ee18cf85be2bc3a28c20daa6723ce8b8608108efa1',
'src/t11c_h3.py':'0f7fb0b2961c04ea2f820fc66decbda323fb397720dc1fd796843d544ec3717a',
'src/t11c_fit.py':'68263de12869a3ff4332db0d6776bcc01fc9132de45453842ce4a4c3f2758361',
'src/t05_statistics.py':'670f8e4b24561bb2eedcad8d8fe4e971a12856cb54b89a2f068fd355316cf6df',
'src/t05_analyze.py':'62cb3162e0ec38b06f0b8773a4566537435eac218e854549fecd66a91c009342',
'src/t05_common.py':'2cc2d44b2f6613482b266b62d67883013765bbcd159c1936b1ca2666894adb9d',
'src/t05_plot.py':'895db220b89ded9983425ee7afb102bda3aec65bdb1fabe8bae481d5bb656e49',
'configs/t04_models.yaml':'62393365746d4ea4af7d9e124eb296ca880791d1fcd3b8acf2704daf24f4a99b'}
CFG=dict(project_id=PROJECT,task_id='T12A',authorized_mimic_test_once=True,bootstrap=2000,bootstrap_seed=20261120,budget_seed=20261121,budget_repeats=200,batch_size=64,cal_n=80634,test_n=80636,other_target_access=False)
def js(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def scaler(p,cpsc=False):
    d=js(p);mu=np.asarray(d['mean']);sd=np.asarray(d['sd']);req(mu.shape==sd.shape==(12,) and np.isfinite(mu).all() and np.isfinite(sd).all() and np.all(sd>0),'SCALER_VALUES');req((d.get('fit_split')=='train' and d.get('n_records')==7064) if cpsc else d.get('fit_folds')==list(range(1,9)),'SCALER_SCOPE');return d

def split_meta(root):
    rr=read(root/'outputs/T11A/split_mimic.csv','subject_id study_id waveform_path category y_AF y_ALL split');d=unique(rr,'subject_id');req(len(d)==161270 and set(r['split'] for r in rr)=={'test','calibration'},'SPLIT_TOTAL');c={k:r for k,r in d.items() if r['split']=='calibration'};t={k:r for k,r in d.items() if r['split']=='test'};req(len(c)==80634 and len(t)==80636,'SPLIT_COUNTS')
    for r in rr:
        a,l=int(r['y_AF']),int(r['y_ALL']);req((a,l,r['category']) in ((0,0,'neither'),(1,1,'AF_only'),(0,1,'AFL_only')),'LABEL_IDENTITY')
    for part,counts in [(c,(4433,659,75542)),(t,(4434,659,75543))]:req(tuple(sum(r['category']==k for r in part.values()) for k in ('AF_only','AFL_only','neither'))==counts,'CLASS_COUNTS')
    ids=('\n'.join(sorted(t))+'\n').encode();req((root/'outputs/T11C/mimic_test_subject_ids.txt').read_bytes()==ids,'TEST_IDS_FREEZE');return c,t,ids

def calibration(root,c):
    joined={k:{} for k in c}
    groups=[('outputs/T11A/scores_mimic_calibration.csv',('M1','M2','M3')),('outputs/T11B/scores_mimic_calibration_m3cpsc.csv',('M3-CPSC',)),('outputs/T11C/scores_mimic_calibration_m4.csv',('M4',)),('outputs/T11C/scores_mimic_calibration_m5.csv',('M5',))]
    for rel,models in groups:
        d=score_join(read(root/rel,'record_id category_v2 '+' '.join(COLS[m]+'_'+k for m in models for k in ('logit','probability'))),c,models)
        for rid,r in d.items():joined[rid].update(r)
    return joined

def run(root):
    import torch,wfdb,yaml
    import t05_common as tc
    import t05_analyze,t05_statistics
    from t04_model import seed_all,import_upstream_xresnet,design_features
    from t04_signal import rr_features,apply_scaler
    from t04_common import checked_lead_order
    from t11c_arch import new_model
    from t11c_fit import fit
    out=root/'outputs/T12A';report=root/'reports/NCHU_5090_A03-T12A_REPORT.md';req(root.name==PROJECT,'PROJECT');refuse(out,report);req(out.parent.resolve()==out.parent.absolute() and report.parent.resolve()==report.parent.absolute(),'OUTPUT_ALIAS')
    req(yaml.safe_load((root/'configs/t12a.yaml').read_text())==CFG,'CONFIG');snapshot={}
    for folder,pin in PINS.items():snapshot.update(verify_manifest(root,root/folder,pin))
    req(entries(root/'models/T04/MANIFEST.sha256')==tc.WEIGHT_HASHES,'T04_WEIGHT_MANIFEST');pre=root/'outputs/T11C/FREEZE_PRE_T12.txt';req(sha(pre)==FREEZE,'PRE_FREEZE_PIN');snapshot.update(verify_receipt(root,pre));snapshot[pre.relative_to(root).as_posix()]=FREEZE
    for rel,h in SOURCE_PINS.items():req(sha(root/rel)==h,'SOURCE_PIN '+rel);snapshot[rel]=h
    for rel in ('src/t11c_h3.py',):snapshot[rel]=sha(root/rel)
    for p in sorted(list((root/'src').glob('t12a_*.py'))+list((root/'tests').glob('test_t12a_*.py'))+[root/'configs/t12a.yaml']):snapshot[p.relative_to(root).as_posix()]=sha(p)
    c,t,ids=split_meta(root);cs=calibration(root,c);h3=unique(read(root/'outputs/T11C/H3_PRECOMPUTED.csv','model E_cf V_cf CI_low_95 CI_high_95 n_cal requested valid failed H3_rule'),'model');req(set(h3)==set(MODELS),'H3_MODELS')
    for m,r in h3.items():req(int(r['n_cal'])==80634 and int(r['requested'])==2000 and int(r['valid'])+int(r['failed'])==2000 and int(r['failed'])<=20 and r['H3_rule']==RULE and np.isfinite([float(r[k]) for k in ('E_cf','V_cf','CI_low_95','CI_high_95')]).all() and float(r['V_cf'])>=0 and float(r['CI_low_95'])<=float(r['CI_high_95']),'H3_PRECOMPUTED '+m)
    raw=(root.parent/'Shared_Data/raw/MIMIC_IV_ECG_v1.0').resolve();req(raw.is_dir(),'RAW_MISSING');inventory=unique(read(root/'outputs/T11A/download_sizes.csv','path sha256 bytes'),'path');req(len(inventory)==322704,'RAW_INVENTORY_COUNT');status=unique(read(root/'outputs/T11A/download_status.csv','path status bytes'),'path');req(set(inventory)==set(status) and all(status[k]['status'] in ('DOWNLOADED_VERIFIED','EXISTING_VERIFIED') and int(status[k]['bytes'])==int(inventory[k]['bytes']) and re.fullmatch('[a-f0-9]{64}',inventory[k]['sha256']) for k in inventory),'RAW_INVENTORY_STATUS')
    scope=WaveScope(raw,t,inventory,out/'TEST_OPENED.flag');ordered=[t[k] for k in sorted(t)];req(len({r['waveform_path'] for r in ordered})==len(t),'DUPLICATE_PATH')
    for r in ordered:scope.stem(r)
    req(shutil.disk_usage(out.parent).free>=500_000_000,'OUTPUT_DISK_SPACE');sc=scaler(root/'models/T04/fold18_scaler.json');cp=scaler(root/'models/T11B/cpsc_scaler.json',True)
    cfg=yaml.safe_load((root/'configs/t04_models.yaml').read_text());req(cfg['threshold_status']=='locked' and cfg['m3_batch_size']==64,'THRESHOLD_CONFIG');thresholds={m:float(cfg[m.lower()+'_threshold_logit']) for m in ('M1','M2','M3')};req(list(thresholds.values())==[-2.61969225980655,-2.58907314820269,-1.94530260562897],'THRESHOLD_DRIFT')
    logistics={m:js(root/f'models/T04/{m.lower()}.json') for m in ('M1','M2')};req(torch.cuda.is_available(),'CUDA_MISSING');seed_all(20261120);torch.use_deterministic_algorithms(True);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False;models={}
    for m,p in WEIGHTS.items():
        req(sha(root/p)==WPINS[m],'WEIGHT_PIN '+m);mod=import_upstream_xresnet(root/'cache/T04/upstream/ecg_ptbxl_benchmarking') if m in ('M3','M3-CPSC') else new_model(m);n=sum(q.numel() for q in mod.parameters());req(n=={'M3':1806722,'M3-CPSC':1806722,'M4':474370,'M5':440066}[m],'PARAM_COUNT '+m);mod.load_state_dict(torch.load(root/p,map_location='cpu',weights_only=True),strict=True);mod.cuda().eval()
        with torch.inference_mode():z=mod(torch.zeros(2,12,5000,device='cuda'));req(z.shape==(2,2) and torch.isfinite(z).all().item(),'CUDA_SMOKE '+m)
        models[m]=mod;log('T12A_MODEL_READY',m,n)
    # Exercise frozen feature/scaler path without patient data before opening.
    x=np.random.default_rng(20261120).normal(0,.1,(5000,12)).astype(np.float32);f=rr_features(x)
    for m,d in logistics.items():v,_=design_features([f],np.asarray(d['impute_medians']),which=m);req(np.isfinite(v@np.asarray(d['coef'])+d['intercept']).all(),'LOGISTIC_SMOKE '+m)
    for d in (sc,cp):a,_=apply_scaler(x,d['mean'],d['sd']);req(a.shape==(12,5000) and a.dtype==np.float32 and np.isfinite(a).all(),'SCALER_SMOKE')
    fit(np.arange(8,dtype=float),np.array([0,1,0,0,1,1,0,1]));check_snapshot(root,snapshot);log('T12A_PREFLIGHT_PASS CAL=80634 TEST=80636 TEST_WAVEFORMS_READ=0')
    fh=begin_once(out,report,snapshot,ids);open_once(out,fh)
    scores=[];parts=out/'score_parts';parts.mkdir()
    for i in range(0,len(ordered),64):
        batch=ordered[i:i+64];features=[];xt=[];xc=[]
        for r in batch:
            x=scope.read(r,checked_lead_order,wfdb);features.append(rr_features(x))
            for d,ls in ((sc,xt),(cp,xc)):
                a,_=apply_scaler(x,d['mean'],d['sd']);req(a.shape==(12,5000) and a.dtype==np.float32 and np.isfinite(a).all(),'SCALED_TENSOR');ls.append(a)
        zz={}
        for m,d in logistics.items():v,_=design_features(features,np.asarray(d['impute_medians']),which=m);zz[m]=np.asarray(v@np.asarray(d['coef'])+d['intercept']).reshape(-1)
        with torch.inference_mode():
            a=torch.from_numpy(np.stack(xt)).cuda();b=torch.from_numpy(np.stack(xc)).cuda()
            for m,mod in models.items():zz[m]=mod(b if m=='M3-CPSC' else a).cpu().numpy();req(zz[m].shape==(len(batch),2),'MODEL_OUTPUT '+m)
        rows=[]
        for j,r in enumerate(batch):
            row=dict(record_id=r['subject_id'],batch_1='NOT_APPLICABLE',category_v2=r['category'])
            for m in MODELS:
                v=float(zz[m][j] if m in logistics else zz[m][j,0]);req(np.isfinite(v),'NONFINITE_SCORE');k=COLS[m];row[k+'_logit']=f'{v:.10f}';row[k+'_probability']=f'{float(expit(v)):.10f}'
                if m not in logistics:
                    v=float(zz[m][j,1]);req(np.isfinite(v),'NONFINITE_AFLT');k=COLS[m].removesuffix('_AF')+'_AFLT';row[k+'_logit']=f'{v:.10f}';row[k+'_probability']=f'{float(expit(v)):.10f}'
            rows.append(row)
        scores.extend(rows)
        # Durable batch scores, never used to resume waveform inference.
        new_file(parts/f'part_{i:06d}.csv',csv_blob(rows))
        if i%1024==0 or i+64>=len(ordered):log('T12A_TEST_SCORE_PROGRESS',min(i+64,len(ordered)),len(ordered))
    req(scope.seen==set(t),'WAVEFORM_SCOPE');score_join(scores,t,MODELS);sp=out/'scores_mimic_test.csv';new_file(sp,csv_blob(scores));sh=sha(sp);log('T12A_TEST_SCORE_PASS',len(scores),'SIX_MODELS=YES SHA256='+sh)
    # From here no raw files or waveform readers are used.
    del scope,models,scores,cs;torch.cuda.empty_cache();log('T12A_SAVED_SCORES_ONLY=YES')
    first=None
    for runno in (1,2):
        req(sha(sp)==sh,'SCORE_DRIFT');cs=calibration(root,c);ts=score_join(read(sp,'record_id category_v2'),t,MODELS);blobs=analyze(c,t,cs,ts,thresholds,h3)
        if runno==1:
            first=blobs
            for n,v in sorted(blobs.items()):new_file(out/n,v)
        else:req(first==blobs and all((out/n).read_bytes()==v for n,v in blobs.items()),'ANALYSIS_NOT_IDENTICAL')
        log('T12A_ANALYSIS_RUN_PASS',runno)
    log('T12A_ANALYSIS_DETERMINISM_PASS=YES');check_snapshot(root,snapshot);req(sha(sp)==sh and sha(out/'FREEZE_RECEIPT.txt')==fh,'FINAL_DRIFT');mf=out/'MANIFEST.sha256';new_file(mf,''.join(f'{sha(p)}  {p.relative_to(out).as_posix()}\n' for p in sorted(out.rglob('*')) if p.is_file()).encode());mh=sha(mf)
    new_file(report,('# T12A execution report\n\nMIMIC machine-label cohort only. Calibration n=80634; test n=80636; all six models scored once. No other target waveform access.\nA5 imported with N1 fit adapter. Sex unavailable in locked MIMIC metadata; subgroup file header-only. H3 variance uses full-precision valid paired bootstrap estimates, ddof=1. Secondary models use the same seed and draws, independently gated. No pooling into H2.\n\nFREEZE_RECEIPT SHA-256: '+fh+'\nScore SHA-256: '+sh+'\nManifest SHA-256: '+mh+'\n\nH1-MIMIC:\n'+(out/'mimic_primary_endpoint.csv').read_text()+'\nH3:\n'+(out/'h3_result.csv').read_text()).encode());log('T12A_MANIFEST_SHA256',mh);log('T12A_PASS TEST_OPENED_ONCE=YES TEST_SCORED=80636 MODELS=6 OTHER_TARGET_TEST_OPENED=NO FROZEN_UNCHANGED=YES ANALYSIS_IDENTICAL=YES')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',required=True);a=p.parse_args();root=Path(a.project_root).resolve()
    try:run(root)
    except Exception:traceback.print_exc();log('T12A_FAIL TEST_OPENED_FLAG_EXISTS='+str((root/'outputs/T12A/TEST_OPENED.flag').exists())+' PARTIAL_OUTPUT_PRESERVED=YES NO_REOPEN');sys.exit(2)
