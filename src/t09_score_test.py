"""One-time held-out score. Reuses frozen T08 inference via explicitly authorised test adapter.

T08.infer accepts an internal 'calibration' working partition only. For this approved
one-time test opening, the adapter passes ONLY IDs proven to belong to T08's
immutable test partition. The internal alias is never saved or used for analysis;
record_id, labels, model inputs and all frozen T08 processing remain unchanged.
"""
import argparse, contextlib, json, os, sys, traceback
from pathlib import Path
import numpy as np
from t09_common import (COHORTS,verify_preflight,receipt,checksum_inputs,load_splits,require,
                        unique_map,stable_write,csv_bytes,utcnow,utc,score_fields)

def score(project,cohort):
    co=cohort.upper();require(co in COHORTS,'UNKNOWN_COHORT')
    root=verify_preflight(project,require_t09=True);r=receipt(root)
    out=root/'outputs/T09';tag=co.lower()
    scores=out/f'scores_{tag}_test.csv';flag=out/f'TEST_OPENED_{co}.flag'
    require(not scores.exists() and not flag.exists(),'TEST_REOPEN_FORBIDDEN '+co)
    # Verify the OTHER cohort status without accessing any waveform.
    for c in COHORTS:
        if c!=co:require(not (out/f'scores_{c.lower()}_test.csv').exists() or (out/f'TEST_OPENED_{c}.flag').exists(),
                         'OTHER_SCORE_WITHOUT_OPEN_FLAG')
    import torch, yaml
    import t08_extension as t08
    from t04_model import seed_all, import_upstream_xresnet
    raw=(root.parent/'Shared_Data/raw').resolve(strict=True)
    require(raw.is_dir() and raw.parent.name=='Shared_Data','RAW_ROOT_MISMATCH')
    cfg=yaml.safe_load((root/'configs/t08_extension.yaml').read_text(encoding='utf-8-sig'))
    t08.gate(root,cfg)                     # Full inherited T08 frozen manifest/model gate.
    data,bad=t08.load_metadata(root,raw)  # Metadata and hashes only; no held-out signals.
    original,flow=t08.eligible(data[co],co,bad[co])
    resplit=t08.split_rows(original,co)
    saved=load_splits(root,co)
    true_test=saved['test'];true_cal=saved['calibration']
    reconstructed=unique_map(resplit)
    require(set(reconstructed)==set(true_test)|set(true_cal),'T08_SPLIT_RECONSTRUCT_ALL_IDS '+co)
    for rid,x in reconstructed.items():
        y=(true_test|true_cal)[rid]
        require(x['split']==y['split'] and x['category']==y['category'] and
                str(x['y_AF'])==str(y['y_AF']) and str(x['y_ALL'])==str(y['y_ALL']) and
                str(x['sex'])==str(y['sex']),'T08_SPLIT_RECONSTRUCT_MISMATCH '+rid)
    selected=[r for r in resplit if r['record_id'] in true_test]
    require(len(selected)==len(true_test) and all(r['split']=='test' for r in selected),'TEST_ID_APPROVAL_SCOPE')
    expected={'SPH':12256,'GEORGIA':5021}
    require(len(selected)==expected[co],'TEST_EXPECTED_COUNT '+co+f' got={len(selected)} expected={expected[co]}')
    # Prepare model exactly as T08 did, before opening the test partition.
    require(torch.cuda.is_available(),'CUDA_NOT_AVAILABLE')
    seed_all(20261120);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32=False
    model_dir=root/'models/T04'
    scaler=json.loads((model_dir/'fold18_scaler.json').read_text(encoding='utf-8'))
    require(scaler['fit_folds']==list(range(1,9)),'SCALER_FOLDS')
    require(np.isfinite(scaler['mean']).all() and np.isfinite(scaler['sd']).all() and min(scaler['sd'])>0,'SCALER_VALUES')
    model=import_upstream_xresnet(root/'cache/T04/upstream/ecg_ptbxl_benchmarking')
    model.load_state_dict(torch.load(model_dir/'m3.pt',map_location='cpu',weights_only=True),strict=True)
    model.to('cuda').eval()
    logistics={k:json.loads((model_dir/(k.lower()+'.json')).read_text(encoding='utf-8')) for k in ('M1','M2')}
    # Scope alias is required solely to invoke the unmodified frozen T08.infer API.
    # It does not modify T08 CSV, cohort metadata, split definitions or source code.
    work=[dict(x,split='calibration') for x in selected]
    require(set(unique_map(work))==set(true_test),'TEST_ALIAS_SCOPE')
    require(not set(unique_map(work))&set(true_cal),'TEST_ALIAS_CAL_OVERLAP')
    require(checksum_inputs(root)==r['hashes'],'FREEZE_CHANGED_BEFORE_TEST_OPEN')
    stamp=utcnow();require(utc(stamp)>utc(r['freeze_utc']),'FREEZE_MUST_PRECEDE_OPEN')
    marker=(f'PROJECT_ID=NCHU_5090_A03\nCOHORT={co}\nTEST_OPENED_UTC={stamp}\n'
            'ONE_TIME_OPENING_APPROVED=YES\nTEST_REOPEN_FORBIDDEN=YES\n'
            'T08_INFER_INTERNAL_CALIBRATION_ALIAS_FOR_AUTHORIZED_TEST=YES\n')
    stable_write(flag,marker.encode('ascii'))  # Atomic, write-once flag BEFORE first waveform read.
    print(f'T09_TEST_OPENED_{co}=YES at={stamp} n={len(work)}',flush=True)
    try:
        # T08.infer prints its original calibration-only logs. Prefix them so no
        # observer mistakes internal T08 scope guards for actual T09 held-out status.
        class LogAdapter:
            def __init__(self,stream):self.stream=stream
            def write(self,s):
                if s.strip():
                    s=s.replace('T08_', 'T09_FROZEN_T08_INTERNAL_').replace('TEST_OPENED=NO','INTERNAL_HELDOUT_WORKSET=NONE')
                return self.stream.write(s)
            def flush(self):return self.stream.flush()
        print(f'T09_T08_INFER_TEST_SCOPE_ALIAS={co} original_test_ids={len(work)}',flush=True)
        with contextlib.redirect_stdout(LogAdapter(sys.stdout)):
            predicted,qcrows=t08.infer(root,raw,co,work,model,'cuda',scaler,logistics)
        require(set(unique_map(predicted))==set(true_test),'TEST_SCORED_ID_MISMATCH')
        require(all(x['batch_1']=='NOT_APPLICABLE' for x in predicted),'TEST_BATCH_COLUMN')
        require(checksum_inputs(root)==r['hashes'],'FROZEN_SOURCE_CHANGED_DURING_SCORE')
        stable_write(scores,csv_bytes(score_fields(),predicted))
    except Exception:
        print(f'T09_TEST_OPENED_{co}=YES TEST_SCORE_INCOMPLETE=YES REOPEN_FORBIDDEN=YES',flush=True)
        raise
    print(f'T09_TEST_SCORE_{co}_PASS count={len(predicted)} TEST_OPENED_ONCE=YES',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',required=True)
    p.add_argument('--cohort',required=True,choices=COHORTS);a=p.parse_args()
    try:score(a.project_root,a.cohort)
    except Exception as e:print('T09_SCORE_FAIL='+str(e),file=sys.stderr,flush=True);traceback.print_exc();sys.exit(2)
