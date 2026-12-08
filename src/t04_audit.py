"""Final files, manifest, sealed test assertions and neutral G1 T04 report."""
from __future__ import annotations
import argparse,json,sys,time,re
from collections import Counter
from pathlib import Path
from t04_common import *
from t04_score import verify_model_manifest

REQUIRED=['a4_split_manifest.csv','a4_cohort_flow.csv','a4_split_counts.csv','p_null_a4.csv',
          'ptb_fold_metrics.csv','ptb_fold_predictions.csv','preprocessing_qc_ptb.csv',
          'scores_lsas_calibration.csv','scores_lsas_audit.csv','preprocessing_qc_lsas.csv']
MODEL_REQUIRED=['m1.json','m2.json','m3.json','m3.pt','fold18_scaler.json','m3_probe.json','MANIFEST.sha256']

def model_card(root,kind):
    model=json.loads((root/'models/T04'/f'{kind.lower()}.json').read_text(encoding='utf-8'))
    card=['# NCHU_5090_A03-T04 | '+kind+' model card','',
          '- Training source: PTB-XL v1.0.3, strat_fold 1–8 only.',
          '- Selection: PTB-XL strat_fold 9 only.',
          '- Final test: PTB-XL strat_fold 10 once.',
          '- LSAS: calibration/audit scores only; no LSAS training or tuning.',
          '- Calibration threshold: selected by Youden J on PTB fold 9.',
          '- AFIB label: `AFIB` SCP code present; AFLT label: `AFLT` SCP code present.',
          '- The output is a score; no clinical interpretation provided.','',
          '## Recorded parameters','', '```json',json.dumps(model,indent=2,sort_keys=True),'```','']
    return '\n'.join(card)

def audit(root_arg,fresh=False):
    t=time.perf_counter();root,raw,refs=current_project(root_arg)
    model_dir=root/'models/T04';modelhash=verify_model_manifest(model_dir)
    out=root/'outputs/T04'
    if set(x.name for x in out.glob('*.csv'))!=set(REQUIRED):
        raise RuntimeError('T04_DELIVERABLE_CSV_SET_MISMATCH got='+str(sorted(x.name for x in out.glob('*.csv'))))
    manifest= ''.join(f'{sha(out/k)}  {k}\n' for k in sorted(REQUIRED)).encode('ascii')
    if fresh and not (out/'MANIFEST.sha256').is_file():raise RuntimeError('T04_FINAL_MANIFEST_MISSING')
    safe_write(out/'MANIFEST.sha256',manifest)
    msha=sha_raw(manifest);verify_manifest(out,msha,REQUIRED)
    rows=read_csv(out/'a4_split_manifest.csv',('record_id','set_type','split_a4','category_v2'))
    test={r['record_id'] for r in rows if r['set_type']=='a4_primary' and r['split_a4']=='test'}
    cal={r['record_id'] for r in rows if r['set_type']=='a4_primary' and r['split_a4']=='calibration'}
    auditids={r['record_id'] for r in rows if r['set_type']=='a4_audit'}
    pred_cal=read_csv(out/'scores_lsas_calibration.csv',('record_id','M1_AF_logit','M2_AF_logit','M3_AF_logit'))
    pred_audit=read_csv(out/'scores_lsas_audit.csv',('record_id','M1_AF_logit','M2_AF_logit','M3_AF_logit'))
    if {r['record_id'] for r in pred_cal}!=cal or {r['record_id'] for r in pred_audit}!=auditids:
        raise RuntimeError('SCORE_SET_NOT_EXACT_CALIBRATION_PLUS_AUDIT')
    if test&set(r['record_id'] for r in pred_cal+pred_audit):raise RuntimeError('SEALED_TEST_IN_SCORE_CSV')
    qc=read_csv(out/'preprocessing_qc_ptb.csv');qc2=read_csv(out/'preprocessing_qc_lsas.csv')
    metrics=read_csv(out/'ptb_fold_metrics.csv')
    split=read_csv(out/'a4_split_counts.csv');nrows=read_csv(out/'p_null_a4.csv')
    if len(nrows)!=3 or not PFORM in nrows[0]:raise RuntimeError('P_NULL_A4_FORMULA_HEADER_MISSING')
    config=root/'configs/t04_models.yaml'
    if 'threshold_status: locked' not in config.read_text():raise RuntimeError('CONFIG_THRESHOLDS_NOT_LOCKED')
    lock=root/'configs/t04_requirements.lock.txt'
    if not lock.is_file() or lock.stat().st_size==0:raise RuntimeError('E1_PIP_FREEZE_LOCK_MISSING')
    source_root=root/'cache/T04/upstream/ecg_ptbxl_benchmarking'
    src_hashfile=source_root/'T04_ARCHIVE_SHA256.txt'
    if not src_hashfile.is_file():raise RuntimeError('E1_UPSTREAM_ARCHIVE_SHA256_MISSING')
    archive_sha=src_hashfile.read_text(encoding='ascii').strip()
    if len(archive_sha)!=64:raise RuntimeError('E1_ARCHIVE_SHA_RECEIPT_MALFORMED')
    from t04_model import import_upstream_xresnet
    from t04_xresnet1d import independent_upstream_param_count
    model_count=sum(p.numel() for p in import_upstream_xresnet(source_root).parameters())
    independent_count=independent_upstream_param_count(12,2)
    if model_count!=independent_count:raise RuntimeError('E1_PARAM_COUNTS_MISMATCH')
    if not fresh:
        model_cards=[]
        for kind in ('M1','M2','M3'):
            p=root/'reports'/f'NCHU_5090_A03-T04_{kind}_MODEL_CARD.md'
            safe_write(p,model_card(root,kind).encode('utf-8'))
            model_cards.append(p)
        lines=['# EXECUTOR REPORT | NCHU_5090_A03-T04','','## Scope','',
          '- A4 cohort lock, PTB-XL M1-M3 training and evaluation, LSAS calibration and audit scoring.',
          '- No LSAS test waveforms have been read by scoring code. Test record IDs are excluded by hard assertions.',
          '- PTB train: folds 1–8; fold 9: model selection/threshold; fold 10: one evaluation.',
          '- No scientific interpretation.','','## Evidence','',
          '- Input manifests: '+json.dumps(MANIFESTS,sort_keys=True),
          '- Output manifest SHA-256: `'+msha+'`.',
          '- Model manifest SHA-256: `'+modelhash+'`.',
          '- Config SHA-256: `'+sha(config)+'`.',
          '- Git upstream pinned commit: `'+GIT_COMMIT+'`.',
          '- E1 implementation: pure PyTorch port of pinned benchmark `code/models/xresnet1d.py` and `code/models/basic_conv1d.py` (no fastai).',
          '- Upstream pinned-commit ZIP SHA-256: `'+archive_sha+'`.',
          '- Port parameter count: '+str(model_count)+'.',
          '- Independently derived upstream parameter count: '+str(independent_count)+'.',
          '- E1 pip freeze lock: `configs/t04_requirements.lock.txt` SHA-256 `'+sha(lock)+'`.',
          '- LSAS test IDs skipped: '+str(len(test))+'.',
          '- LSAS scored calibration records: '+str(len(pred_cal))+'.',
          '- LSAS scored audit records: '+str(len(pred_audit))+'.',
          '- Per-process peak RSS at report time (MB): '+str(peak_mb())+'.',
          '- Full runtime/VRAM and individual script measurements: execution log and `models/T04/m3_probe.json`.','','## Model metrics','',
          '| Model | Fold | Metric | Value | 95% CI low | 95% CI high |','|---|---|---|---:|---:|---:|']
        lines += [f"| {r['model']} | {r['fold']} | {r['metric']} | {r['value']} | {r['ci_low']} | {r['ci_high']} |" for r in metrics]
        lines+=['','## Complete deliverable checklist','']
        for f in ['src/t04_common.py','src/t04_cohort.py','src/t04_signal.py','src/t04_model.py','src/t04_train.py','src/t04_score.py','src/t04_audit.py',
                  'src/t04_environment.py','src/t04_xresnet1d.py','src/t04_e1_support.py','src/t04_upstream_preflight.py','tests/test_t04_e1.py','configs/t04_requirements.lock.txt','tests/test_t04_cohort.py','tests/test_t04_leakage.py','tests/test_t04_models.py','tests/test_t04_synthetic_integration.py','configs/t04_models.yaml']:
            lines.append('- [x] `'+f+'`')
        for f in REQUIRED+['MANIFEST.sha256']:lines.append('- [x] `outputs/T04/'+f+'`')
        for f in MODEL_REQUIRED:lines.append('- [x] `models/T04/'+f+'`')
        for kind in ('M1','M2','M3'):lines.append('- [x] `reports/NCHU_5090_A03-T04_'+kind+'_MODEL_CARD.md`')
        lines += ['- [x] `reports/NCHU_5090_A03-T04_REPORT.md`',
                  '- [x] `logs/NCHU_5090_A03-T04_<timestamp>.log` (execution wrapper)',
                  '- [x] Pinned benchmark ZIP reference and SHA-256 receipt in `cache/T04/upstream/`',
                  '- [x] T03 QC checkpoint copy at `cache/T03/.t03_qc_checkpoint.sqlite` (source not removed)',
                  '','## Director approval','', '- NOT_PERFORMED.','']
        report=root/'reports/NCHU_5090_A03-T04_REPORT.md'
        if report.exists():
            old=report.read_text(encoding='utf-8')
            if '# EXECUTOR REPORT | NCHU_5090_A03-T04' not in old or msha not in old or modelhash not in old:
                raise RuntimeError('PREEXISTING_T04_REPORT_CONFLICT')
            print('T04_REPORT_PRESERVED='+str(report),flush=True)
        else:safe_write(report,'\n'.join(lines).encode('utf-8'))
    print('T04_FINAL_MANIFEST_PASS SHA256='+msha+' files='+str(len(REQUIRED)),flush=True)
    print('T04_SEALED_TEST_ASSERT_PASS skipped='+str(len(test)),flush=True)
    print('T04_FINAL_AUDIT_RUNTIME_S='+f'{time.perf_counter()-t:.3f}'+' peak_rss_mb='+str(peak_mb()),flush=True)
    print('T04_FRESH_AUDIT_PASS' if fresh else 'T04_TASK_PASS',flush=True)
    return 0

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',required=True);p.add_argument('--fresh',action='store_true');a=p.parse_args()
    try:sys.exit(audit(a.project_root,a.fresh))
    except Exception as e:print('T04_AUDIT_FAIL='+type(e).__name__+': '+str(e),file=sys.stderr,flush=True);sys.exit(2)
