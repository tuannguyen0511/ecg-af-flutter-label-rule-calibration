"""Score LSAS calibration and audit only. A4 LSAS test is forbidden at waveform/model boundary."""
from __future__ import annotations
import argparse,csv,json,math,os,sys,time
from pathlib import Path
from collections import Counter
import numpy as np
from t04_common import *
from t04_signal import record_stem,load_physical,apply_scaler,signal_features,summarize_feature_qc
from t04_model import seed_all,design_features,import_upstream_xresnet
from t04_train import make_feature_cache,features_for,torch_loader,iterate_epoch

SCORE_FIELDS=['record_id','batch_1','category_v2','M1_AF_logit','M1_AF_probability','M2_AF_logit','M2_AF_probability',
              'M3_AF_logit','M3_AF_probability','M3_AFLT_logit','M3_AFLT_probability']

def enumerate_scoreable(root,raw):
    splits=read_csv(root/'outputs/T04/a4_split_manifest.csv',('record_id','set_type','split_a4','batch_1','category_v2'))
    allowed={};test=set();a4_ids=set();audit_ids=set();cal_ids=set()
    for r in splits:
        rid=r['record_id']
        if rid in a4_ids:raise RuntimeError('A4_DUPLICATE_SPLIT_RECORD_ID')
        a4_ids.add(rid)
        if r['set_type']=='a4_primary':
            if not 1<=int(r['batch_1'])<=10:raise RuntimeError('BAD_A4_PRIMARY_BATCH')
            if r['split_a4']=='test':test.add(rid)
            elif r['split_a4']=='calibration':allowed[rid]=r;cal_ids.add(rid)
            else:raise RuntimeError('BAD_A4_PRIMARY_SPLIT')
        elif r['set_type']=='a4_audit':
            if not 11<=int(r['batch_1'])<=46 or r['split_a4']:
                raise RuntimeError('AUDIT_RECORD_HAS_SPLIT_OR_BAD_BATCH')
            allowed[rid]=r;audit_ids.add(rid)
        else:raise RuntimeError('UNKNOWN_A4_SET_TYPE')
    if test&set(allowed) or cal_ids&audit_ids or len(cal_ids|audit_ids|test)!=len(splits):
        raise RuntimeError('LSAS_SEALED_TEST_PARTITION_OVERLAP')
    print('T04_LSAS_TEST_IDS_SKIPPED='+str(len(test))+' WAVEFORMS_NEVER_OPENED=YES',flush=True)
    # Read only the allowed rows into memory; DO NOT load labels/headers of test IDs.
    source=root/'outputs/T02/lsas_labels_v2.csv'
    seen=set();score_rows=[]
    with source.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        for s in reader:
            rid=s['record_id']
            if rid not in allowed:continue
            r=allowed[rid]
            if rid in seen:raise RuntimeError('ALLOWED_SOURCE_ID_DUPLICATE')
            seen.add(rid)
            if s['category_v2']!=r['category_v2'] or s['batch_1']!=r['batch_1']:
                raise RuntimeError('LSAS_T02_A4_MANIFEST_DISAGREE')
            stem=record_stem(raw,s['source_header'])
            # Mandatory hard stop: any forbidden record ID may never reach signal_features or the CNN loader.
            if rid in test:raise RuntimeError('LSAS_TEST_WAVEFORM_ACCESS_BLOCKED')
            score_rows.append(dict(dataset='lsas',record_id=rid,batch_1=r['batch_1'],category_v2=r['category_v2'],
                                   split_a4=r['split_a4'],set_type=r['set_type'],label_group=r['category_v2'],
                                   _stem=str(stem),y_AF=s['af_code_present'],y_AFLT=s['afl_code_present']))
    if seen!=set(allowed):raise RuntimeError('LSAS_ALLOWED_SOURCE_JOIN_MISSING')
    score_rows.sort(key=lambda r:r['record_id'])
    return score_rows,test

def verify_model_manifest(folder):
    import re
    m=folder/'MANIFEST.sha256'
    if not m.is_file():raise RuntimeError('MODEL_MANIFEST_MISSING')
    entries={}
    for line in m.read_text(encoding='ascii').splitlines():
        mat=re.fullmatch(r'([0-9a-f]{64})  ([A-Za-z0-9_.-]+)',line)
        if not mat:raise RuntimeError('MODEL_MANIFEST_LINE_INVALID')
        h,n=mat.groups()
        if n in entries or not (folder/n).is_file() or sha(folder/n)!=h:raise RuntimeError('MODEL_FILE_HASH_MISMATCH '+n)
        entries[n]=h
    if not {'m1.json','m2.json','m3.json','m3.pt','fold18_scaler.json'}.issubset(entries):
        raise RuntimeError('MODEL_MANIFEST_MISSING_REQUIRED_FILES')
    return sha(m)

def prediction_batch(rows,model_dir,repo,seal):
    from scipy.special import expit
    import torch
    z={}
    for kind in ('M1','M2'):
        m=json.loads((model_dir/f'{kind.lower()}.json').read_text())
        X,_=design_features(rows,np.asarray(m['impute_medians']),which=kind)
        logits=X@np.asarray(m['coef'])+m['intercept']
        z[kind]=logits
    scaler=json.loads((model_dir/'fold18_scaler.json').read_text())
    if scaler.get('fit_folds')!=list(range(1,9)):
        raise RuntimeError('TRAIN_FOLD_ONLY_SCALER_ASSERT_FAIL')
    cnn=import_upstream_xresnet(repo)
    cnn.load_state_dict(torch.load(str(model_dir/'m3.pt'),map_location='cpu',weights_only=True))
    device='cuda' if torch.cuda.is_available() else 'cpu'
    cnn=cnn.to(device);cnn.eval()
    result=[]
    # Never give a test ID to a model, including the model's DataLoader constructor.
    if set(r['record_id'] for r in rows)&seal:raise RuntimeError('LSAS_TEST_ID_PASSED_TO_MODEL')
    with torch.inference_mode():
        for i in range(0,len(rows),64):
            batch=rows[i:i+64]
            tensors=[]
            for r in batch:
                if r['record_id'] in seal:raise RuntimeError('LSAS_TEST_ID_PASSED_TO_MODEL')
                x,affected=apply_scaler(load_physical(r['_stem']),scaler['mean'],scaler['sd'])
                tensors.append(x)
            x=torch.from_numpy(np.stack(tensors)).to(device)
            logits=cnn(x).detach().cpu().numpy()
            for j,r in enumerate(batch):
                k=i+j
                a=float(logits[j,0]);b=float(logits[j,1]);x1=float(z['M1'][k]);x2=float(z['M2'][k])
                result.append({'record_id':r['record_id'],'batch_1':r['batch_1'],'category_v2':r['category_v2'],
                    'M1_AF_logit':f'{x1:.10f}','M1_AF_probability':f'{float(expit(x1)):.10f}',
                    'M2_AF_logit':f'{x2:.10f}','M2_AF_probability':f'{float(expit(x2)):.10f}',
                    'M3_AF_logit':f'{a:.10f}','M3_AF_probability':f'{float(expit(a)):.10f}',
                    'M3_AFLT_logit':f'{b:.10f}','M3_AFLT_probability':f'{float(expit(b)):.10f}'})
            if i and i%4096==0:print('T04_SCORING_PROGRESS='+str(i)+'/'+str(len(rows)),flush=True)
    return result

def run(project,repo,verify_only=False):
    t0=time.perf_counter();root,raw,_=current_project(project)
    seed_all(20261120)
    folder=root/'models/T04'; print('T04_MODEL_MANIFEST_SHA256='+verify_model_manifest(folder),flush=True)
    config=root/'configs/t04_models.yaml'
    if not config.is_file() or 'threshold_status: locked' not in config.read_text(encoding='utf-8'):
        raise RuntimeError('THRESHOLD_CONFIG_NOT_LOCKED')
    scored,test=enumerate_scoreable(root,raw['lsas_raw'])
    ncal=sum(r['split_a4']=='calibration' for r in scored)
    naudit=sum(r['set_type']=='a4_audit' for r in scored)
    print(f'T04_ALLOWED_SIGNAL_READS calibration={ncal} audit={naudit} test_skipped={len(test)}',flush=True)
    con=make_feature_cache(root/'cache/T04/lsas_features.sqlite',sha(Path(__file__))+'|'+MANIFESTS['T02']+'|'+MANIFESTS['T03'])
    try:rows=features_for(scored,con)
    finally:con.close()
    if set(r['record_id'] for r in rows)&test:raise RuntimeError('SEALED_TEST_LEAK_AFTER_FEATURES')
    predictions=prediction_batch(rows,folder,repo,test)
    by_id={r['record_id']:r for r in rows}
    cal=[r for r in predictions if by_id[r['record_id']]['split_a4']=='calibration']
    audit=[r for r in predictions if by_id[r['record_id']]['set_type']=='a4_audit']
    if len(cal)!=ncal or len(audit)!=naudit or (set(r['record_id'] for r in cal)|set(r['record_id'] for r in audit))&test:
        raise RuntimeError('SEALED_TEST_OUTPUT_FAIL')
    outputs=root/'outputs/T04'
    for name,group in [('scores_lsas_calibration.csv',cal),('scores_lsas_audit.csv',audit)]:
        data=csv_bytes(SCORE_FIELDS,group)
        if verify_only and not (outputs/name).exists():raise RuntimeError('RE_SCORE_OUTPUT_MISSING')
        print('T04_SCORE_'+safe_write(outputs/name,data)+'='+name+' rows='+str(len(group)),flush=True)
    qcs=summarize_feature_qc(rows)
    safe_write(outputs/'preprocessing_qc_lsas.csv',csv_bytes(['dataset','label_group','N','QRS_FAIL','qrs_fail_rate','nan_affected_records'],qcs))
    print('T04_LSAS_TEST_SEALED_PASS skipped='+str(len(test)),flush=True)
    print('T04_SCORING_RUNTIME_S='+f'{time.perf_counter()-t0:.3f}'+' peak_rss_mb='+str(peak_mb()),flush=True)
    if verify_only:print('T04_SAVED_WEIGHTS_RESCORING_IDENTICAL_PASS',flush=True)
    else:print('T04_SCORE_TASK_PASS',flush=True)
    return 0

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',required=True);p.add_argument('--repo',required=True)
    p.add_argument('--verify-only',action='store_true');a=p.parse_args()
    try:sys.exit(run(a.project_root,a.repo,a.verify_only))
    except Exception as e:print('T04_SCORE_FAIL='+type(e).__name__+': '+str(e),file=sys.stderr,flush=True);sys.exit(2)
