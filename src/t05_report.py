"""Neutral technical deliverable report; cannot change frozen outputs."""
from __future__ import annotations
import argparse,json,sys,time
from pathlib import Path
from t05_common import (verify_inputs,test_id_list,ensure_receipt,verify_sha_manifest,sha_file,
                        csv_rows,stable_write,finalize_manifest)

def run(project):
    root,lock,source,source_sha=verify_inputs(project)
    ids,_=test_id_list(root);receipt=ensure_receipt(root,source,source_sha,ids)
    manifest=finalize_manifest(root,verify_only=True)
    out=root/'outputs/T05';files=sorted(x.name for x in out.iterdir() if x.is_file())
    primary=csv_rows(out/'primary_endpoint.csv');reps=csv_rows(out/'bootstrap_replicates_m3.csv')
    failures=sum(r['status']!='VALID' for r in reps)
    expected=['src/t05_common.py','src/t05_freeze.py','src/t05_score_once.py',
       'src/t05_statistics.py','src/t05_analyze.py','src/t05_plot.py','src/t05_report.py',
       'configs/t05_analysis.yaml','configs/t05_A5_inline_spec.txt','outputs/T05/FREEZE_RECEIPT.txt',
       'outputs/T05/TEST_OPENED.flag','outputs/T05/scores_lsas_test.csv',
       'outputs/T05/primary_endpoint.csv','outputs/T05/bootstrap_replicates_m3.csv',
       'outputs/T05/secondary_models_endpoint.csv','outputs/T05/between_model_brier.csv',
       'outputs/T05/cell_metrics.csv','outputs/T05/intercept_only_variant.csv',
       'outputs/T05/source_only.csv','outputs/T05/label_budget.csv',
       'outputs/T05/v1_consistency.csv','outputs/T05/sex_subgroups_exploratory.csv',
       'outputs/T05/MANIFEST.sha256']
    expected+=['outputs/T05/calibration_plot_m3_C%d.%s'%(i,x) for i in range(1,5) for x in ('csv','png')]
    expected+=['tests/test_t05_statistics.py','tests/test_t05_safety.py']
    report=['# NCHU_5090_A03-T05 | EXECUTOR TECHNICAL REPORT','',
      'STATUS: T05_ANALYSIS_PASS (subject to successful manifest and reproducibility validation).',
      'No scientific interpretation is supplied.','',
      '## Frozen provenance','',
      f'- A5_SOURCE: `{source}`','- A5 source SHA-256: `'+source_sha+'`',
      '- Freeze receipt SHA-256: `'+sha_file(receipt)+'`',
      '- T04 weights manifest SHA-256: `'+sha_file(root/'models/T04/MANIFEST.sha256')+'`',
      '- T04 locked config SHA-256: `'+sha_file(root/'configs/t04_models.yaml')+'`',
      '- T05 outputs manifest SHA-256: `'+manifest+'`',
      '', '## Input manifests']
    for n in ('T01','T02','T03','T04'):
        report.append(f'- {n}: `{sha_file(root/f"outputs/{n}/MANIFEST.sha256")}`')
    report+=['','## One-time opening and bootstrap evidence','',
       '- '+(out/'TEST_OPENED.flag').read_text(encoding='ascii').replace('\n','; ').strip(),
       f'- T05 test scores: N={len(csv_rows(out/"scores_lsas_test.csv"))}; SHA-256 `{sha_file(out/"scores_lsas_test.csv")}`',
       f'- Bootstrap: B={len(reps)}; invalid={failures}; valid={len(reps)-failures}',
       '- Second analysis run must produce byte-identical output files using saved test scores only.',
       '', '## Primary endpoint (no interpretation)','',
       '| Metric | Estimate | 95% CI low | 95% CI high | Criterion |',
       '|---|---:|---:|---:|---|']
    for r in primary:
        report.append('| '+ ' | '.join([r['metric'],r['point_estimate'],r['ci_low_95'],r['ci_high_95'],r['confirmatory_criterion']])+' |')
    report+=['','## Deliverable checklist','']
    for x in sorted(expected):report.append(f'- [{"x" if (root/x).is_file() else " "}] `{x}`')
    report+=['','## Output SHA-256','']
    for filename in files:
        report.append(f'- `{filename}`: `{sha_file(out/filename)}`')
    report+=['','## Reproduction commands','',
      'Run in `.venv_t04` from project root:',
      '1. `python src/t05_freeze.py --project-root <root>` (before first opening only).',
      '2. `python src/t05_score_once.py --project-root <root>` (one time only; never rerun).',
      '3. `python src/t05_analyze.py --project-root <root>`.',
      '4. `python src/t05_analyze.py --project-root <root> --verify-only` (no waveform access).',
      '5. `python src/t05_report.py --project-root <root>`.',
      '','Forbidden: repeat Step 2, change analysis code after freeze, or overwrite T01–T04.','']
    target=root/'reports/NCHU_5090_A03-T05_REPORT.md'
    content=('\n'.join(report)).encode('utf-8')
    state=stable_write(target,content)
    print('T05_REPORT_'+state+'='+str(target)+' sha256='+sha_file(target),flush=True)
    return 0

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',required=True);a=p.parse_args()
    try:sys.exit(run(a.project_root))
    except Exception as e:
        import traceback
        traceback.print_exc();print('T05_REPORT_FAIL='+str(e),file=sys.stderr,flush=True);sys.exit(2)
