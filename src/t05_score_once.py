"""One-time test waveform opening. A prior TEST_OPENED marker is irrevocable."""
from __future__ import annotations
import argparse,csv,json,math,os,sys,time
from pathlib import Path
import numpy as np
from t05_common import (verify_inputs,test_id_list,ensure_receipt,verify_score_partition,sha_file,utc_now,
                        stable_write,csv_blob,csv_rows)

FIELDS=['record_id','batch_1','category_v2','M1_AF_logit','M1_AF_probability',
        'M2_AF_logit','M2_AF_probability','M3_AF_logit','M3_AF_probability',
        'M3_AFLT_logit','M3_AFLT_probability']

def collect_test(root,raw,test_by_id):
    """Joins only an explicit allowlist. Pre-open call is restricted to calibration."""
    from t04_signal import record_stem
    source=root/'outputs/T02/lsas_labels_v2.csv';found={}
    with source.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            rid=row['record_id']
            if rid not in test_by_id:continue
            if rid in found:raise RuntimeError('T05_DUPLICATE_TEST_SOURCE_ID')
            meta=test_by_id[rid]
            if row['category_v2']!=meta['category_v2'] or row['batch_1']!=meta['batch_1']:
                raise RuntimeError('T05_TEST_SOURCE_METADATA_MISMATCH')
            found[rid]=dict(record_id=rid,batch_1=meta['batch_1'],category_v2=meta['category_v2'],
                            _stem=str(record_stem(raw,row['source_header'])))
    if set(found)!=set(test_by_id):raise RuntimeError('T05_TEST_RAW_JOIN_INCOMPLETE')
    return [found[k] for k in sorted(found)]

def score_test(root,model_dir,repo,rows,progress_label='T05_TEST_SCORE_PROGRESS'):
    """One waveform load per record in each scoring batch. Unmodified T04 preprocessing/weights."""
    import torch
    from scipy.special import expit
    from t04_signal import load_physical,rr_features,apply_scaler
    from t04_model import import_upstream_xresnet,design_features,seed_all
    seed_all(20261120)
    artifacts={k:json.loads((model_dir/f'{k.lower()}.json').read_text(encoding='utf-8')) for k in ('M1','M2')}
    scaler=json.loads((model_dir/'fold18_scaler.json').read_text(encoding='utf-8'))
    if scaler.get('fit_folds')!=list(range(1,9)):raise RuntimeError('T05_SCALER_FOLD_LEAKAGE')
    if not torch.cuda.is_available():raise RuntimeError('T05_CUDA_GPU_REQUIRED')
    device=torch.device('cuda:0')
    model=import_upstream_xresnet(repo)
    model.load_state_dict(torch.load(str(model_dir/'m3.pt'),map_location='cpu',weights_only=True),strict=True)
    model=model.to(device).eval()
    result=[];qrs_fail=0;nonfinite=0
    for start in range(0,len(rows),64):
        batch=rows[start:start+64];tensor=[];features=[]
        for r in batch:
            physical=load_physical(r['_stem'])
            f=rr_features(physical)
            f['nonfinite_record']=int(not np.isfinite(physical).all())
            qrs_fail+=int(f['qrs_fail']);nonfinite+=f['nonfinite_record']
            features.append({**r,**f})
            norm,affected=apply_scaler(physical,scaler['mean'],scaler['sd'])
            tensor.append(norm)
        z={}
        for kind in ('M1','M2'):
            artifact=artifacts[kind]
            features_x,_=design_features(features,np.asarray(artifact['impute_medians']),which=kind)
            z[kind]=np.asarray(features_x@np.asarray(artifact['coef'])+artifact['intercept'])
        with torch.inference_mode():
            cuda_x=torch.from_numpy(np.stack(tensor)).to(device)
            cnn_logits=model(cuda_x).cpu().numpy()
        for ix,r in enumerate(batch):
            l1=float(z['M1'][ix]);l2=float(z['M2'][ix]);l3=float(cnn_logits[ix,0]);la=float(cnn_logits[ix,1])
            result.append({'record_id':r['record_id'],'batch_1':r['batch_1'],'category_v2':r['category_v2'],
                           'M1_AF_logit':f'{l1:.10f}','M1_AF_probability':f'{float(expit(l1)):.10f}',
                           'M2_AF_logit':f'{l2:.10f}','M2_AF_probability':f'{float(expit(l2)):.10f}',
                           'M3_AF_logit':f'{l3:.10f}','M3_AF_probability':f'{float(expit(l3)):.10f}',
                           'M3_AFLT_logit':f'{la:.10f}','M3_AFLT_probability':f'{float(expit(la)):.10f}'})
        print(f'{progress_label}={len(result)}/{len(rows)}',flush=True)
    print(f'T05_TEST_FEATURE_QC_COUNTS QRS_FAIL={qrs_fail} NONFINITE_RECORDS={nonfinite}',flush=True)
    return result

def run(project):
    start=time.perf_counter()
    root,lock,source,source_sha=verify_inputs(project)
    ids,calids=test_id_list(root)
    ensure_receipt(root,source,source_sha,ids,create=False)
    cal,test=verify_score_partition(root)
    if set(test)!=set(ids) or set(cal)!=set(calids):raise RuntimeError('T05_FROZEN_TEST_ID_MISMATCH')
    marker=root/'outputs/T05/TEST_OPENED.flag';target=root/'outputs/T05/scores_lsas_test.csv'
    if marker.exists() or target.exists():raise RuntimeError('T05_TEST_ALREADY_OPENED_REOPEN_FORBIDDEN')
    # All possible pre-open checks must happen before creating the one-time marker.
    repo=root/'cache/T04/upstream/ecg_ptbxl_benchmarking';model_dir=root/'models/T04'
    if not repo.is_dir():raise RuntimeError('T05_PINNED_UPSTREAM_REPO_MISSING')
    if not (root/'.venv_t04').is_dir():raise RuntimeError('T05_VENV_T04_MISSING')
    from t04_common import current_project
    _,raw,_=current_project(str(root))
    from t04_model import import_upstream_xresnet
    # Instantiation/commit verification occurs before opening test records.
    import_upstream_xresnet(repo)
    # Pre-open control: process one A4 calibration waveform through EXACT T04 pipeline and
    # compare with its saved T04 calibration score. No test waveform/header is accessed.
    calibration_id=sorted(cal)[0]
    calraw=collect_test(root,raw['lsas_raw'],{calibration_id:cal[calibration_id]})
    smoke=score_test(root,model_dir,repo,calraw,progress_label='T05_CALIBRATION_PREOPEN_SMOKE')
    saved={r['record_id']:r for r in csv_rows(root/'outputs/T04/scores_lsas_calibration.csv',('record_id','M3_AF_logit'))}
    if calibration_id not in saved:raise RuntimeError('T05_CALIBRATION_SMOKE_SAVED_SCORE_MISSING')
    for kind in ('M1','M2','M3'):
        name=kind+'_AF_logit';error=abs(float(smoke[0][name])-float(saved[calibration_id][name]))
        if error>1e-3:raise RuntimeError('T05_PREOPEN_T04_PREPROCESSING_SCORE_MISMATCH '+name+' delta='+str(error))
    print('T05_PREOPEN_CALIBRATION_SCORE_MATCH_PASS TEST_OPENED=NO',flush=True)
    # Exclusive durable boundary: ANY interruption after this point prohibits re-opening.
    timestamp=utc_now()
    with marker.open('x',encoding='ascii',newline='\n') as f:
        f.write('PROJECT_ID=NCHU_5090_A03\nTASK_ID=T05\nTEST_OPENED_UTC='+timestamp+'\n'
                +'A4_TEST_N='+str(len(ids))+'\nFREEZE_RECEIPT_SHA256='+sha_file(root/'outputs/T05/FREEZE_RECEIPT.txt')+'\n'
                +'TEST_REOPEN_FORBIDDEN=YES\n')
        f.flush();os.fsync(f.fileno())
    print('TEST_OPENED timestamp='+timestamp+' records='+str(len(ids))+' receipt_sha256='+sha_file(root/'outputs/T05/FREEZE_RECEIPT.txt'),flush=True)
    rows=collect_test(root,raw['lsas_raw'],test)
    predictions=score_test(root,model_dir,repo,rows)
    if len(predictions)!=len(ids) or [r['record_id'] for r in predictions]!=ids:
        raise RuntimeError('T05_TEST_SCORE_INCOMPLETE')
    # Single write; no partial scores are published as complete.
    stable_write(target,csv_blob(FIELDS,predictions))
    print('T05_TEST_SCORE_ONCE_PASS rows='+str(len(predictions))+' sha256='+sha_file(target)
          +' runtime_s='+f'{time.perf_counter()-start:.3f}',flush=True)
    return 0

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--project-root',required=True);arg=a.parse_args()
    try:sys.exit(run(arg.project_root))
    except Exception as e:
        import traceback
        traceback.print_exc();print('T05_SCORE_ONCE_FAIL='+type(e).__name__+': '+str(e),file=sys.stderr,flush=True);sys.exit(2)
