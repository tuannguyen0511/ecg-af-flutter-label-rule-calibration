"""T06 orchestration, manifest replay, and neutral report. Never loads LSAS test scores/waveforms."""
from __future__ import annotations
import argparse,sys,time,platform,traceback
from pathlib import Path
from t06_common import verify_inputs,finalize,sha_file,verify_manifest,EXPECTED
from t06_audit import load_part1,make_blobs
from t06_tables import make_tables,plot_audit

def run(root,verify_only=False,report_only=False):
    begin=time.perf_counter()
    root,thresholds,input_details=verify_inputs(root)
    if report_only:
        if not (root/'outputs/T06/MANIFEST.sha256').is_file():raise RuntimeError('T06_REPORT_BEFORE_OUTPUTS')
        items=verify_manifest(root/'outputs/T06/MANIFEST.sha256')
        must=['a4_audit_group_summary.csv','a4_audit_pairwise_auroc.csv','a4_audit_batch_table.csv',
              'table1_cohort_flow.tex','table2_ptb_fold_performance.csv',
              'table3_four_cell_metrics.csv','table4_primary_secondary_endpoints.csv','table5_label_budget.csv',
              'figure_t05_m3_calibration_2x2.png','figure_t05_E_with_CI.png','figure_t05_label_budget.png',
              'figure_a4_audit_group_boxplot.png','figure_a4_audit_batch_medians.png']
        if not set(must).issubset(items):raise RuntimeError('T06_REPORT_REQUIRED_OUTPUT_MISSING')
        checklist=['src/t06_common.py','src/t06_audit.py','src/t06_tables.py','src/t06_run.py','src/t06_environment.py',
           'tests/test_t06_audit.py','tests/test_t06_tables.py','tests/test_t06_integration.py',
           'configs/t06_audit.yaml','outputs/T06/MANIFEST.sha256'] + ['outputs/T06/'+x for x in sorted(items)]
        lines=['# NCHU_5090_A03-T06 | EXECUTOR TECHNICAL REPORT','','PROJECT_ID=NCHU_5090_A03  TASK_ID=T06',
           'STATUS=T06_TECHNICAL_PASS (after deterministic replay).','',
           'No new LSAS test statistics, waveform access, or T05 reanalysis were performed.',
           'The Part 1 input set contains only A4 calibration and audit score records.',
           'Part 2 copies or reformats frozen T03-T05 table/plot source CSV values.',
           'AFL-T score has no locked AFL-T threshold in T04; fraction >= threshold is NA.','',
           '## Rounding and source-value assertions','',
           '- Tables only: Brier/endpoint-type values use 4 significant digits; AUROC, AUPRC, and slopes use 3 significant digits.',
           '- Counts, batch identifiers, class labels, and categorical values are not rounded.',
           '- TeX tables and presentation CSVs derive each numerical cell from a frozen source CSV string.',
           '- The program asserts formatting against source values for all copied cells and verifies byte-identical replay.',
           '- AUC comparisons: first group is positive; AUC(G3,G2) is 1-AUC(G2,G3) for the expected-value audit only.',
           '', '## Frozen input SHA-256']
        for k in ('T02','T03','T04','T05'):
            lines.append(f'- outputs/{k}/MANIFEST.sha256: `{EXPECTED[k]}`')
        lines.extend([f'- models/T04/MANIFEST.sha256: `{input_details["model_manifest_sha256"]}`',
           f'- configs/t04_models.yaml: `{sha_file(root/"configs/t04_models.yaml")}`',
           f'- plan/AMENDMENT_A5_ANALYSIS_SPEC.md: `{input_details["A5_sha256"]}`',
           f'- outputs/T06/MANIFEST.sha256: `{sha_file(root/"outputs/T06/MANIFEST.sha256")}`',
           '', '## Output SHA-256', ''])
        for filename,h in sorted(items.items()):lines.append(f'- `{filename}`: `{h}`')
        lines+=['','## Deliverable checklist','']
        for rel in checklist:lines.append(f'- [{"x" if (root/rel).is_file() else " "}] `{rel}`')
        lines+=['','## Execution','',
            '- `.venv_t04\\Scripts\\python.exe src\\t06_run.py --project-root <workspace>`',
            '- `.venv_t04\\Scripts\\python.exe src\\t06_run.py --project-root <workspace> --verify-only`',
            '- `.venv_t04\\Scripts\\python.exe src\\t06_run.py --project-root <workspace> --report-only`',
            '- See `logs/NCHU_5090_A03-T06_<timestamp>.log` for Python/environment versions and measured runtime/RSS.',
            '', '## Unchanged data boundary','',
            '- A4 test waveforms: not accessed.',
            '- T05 scores_lsas_test.csv: never opened as a table for Part 1 or 2.',
            '- No new LSAS A4 test statistics; no frozen files modified.','']
        report=root/'reports/NCHU_5090_A03-T06_REPORT.md'
        content='\n'.join(lines).encode('utf-8')
        # Report is deterministic and may be reused with the same frozen inputs.
        from t06_common import safe_write
        status=safe_write(report,content)
        print(f'T06_REPORT_{status}={report} sha256={sha_file(report)}',flush=True)
        return 0
    print(f'PROJECT_ID=NCHU_5090_A03 TASK_ID=T06 MODE={"VERIFY_ONLY" if verify_only else "RUN"}',flush=True)
    records,excluded=load_part1(root)
    import yaml
    config=yaml.safe_load((root/'configs/t06_audit.yaml').read_text(encoding='utf-8'))
    if config.get('project_id')!='NCHU_5090_A03' or config.get('task_id')!='T06' or config.get('bootstrap_replicates')!=2000 or config.get('bootstrap_seed')!=20261122:
        raise RuntimeError('T06_FROZEN_CONFIG_UNEXPECTED')
    blobs,groups,batches=make_blobs(records,thresholds,bootstrap_n=config['bootstrap_replicates'],seed=config['bootstrap_seed'])
    plot_audit(groups,batches,blobs)
    # This function has a fixed source allowlist excluding scores_lsas_test.csv and all waveforms.
    blobs.update(make_tables(root))
    manifest=finalize(root,blobs,verify_only=verify_only)
    runtime=time.perf_counter()-begin
    try:
        import psutil
        m=psutil.Process().memory_info()
        peak=getattr(m,'peak_wset',m.rss)/1e6
    except Exception:peak=float('nan')
    print(f'T06_PER_SCRIPT_RUNTIME_S={runtime:.3f} PEAK_RSS_MB={peak:.3f}',flush=True)
    print('T06_NO_NEW_LSAS_TEST_STATISTICS_PASS',flush=True)
    print('T06_FRESH_DETERMINISM_PASS' if verify_only else 'T06_OUTPUT_GENERATION_PASS',flush=True)
    return 0

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',required=True)
    g=p.add_mutually_exclusive_group();g.add_argument('--verify-only',action='store_true');g.add_argument('--report-only',action='store_true')
    a=p.parse_args()
    try:sys.exit(run(a.project_root,a.verify_only,a.report_only))
    except Exception as e:
        traceback.print_exc()
        print('T06_TASK_FAIL='+type(e).__name__+': '+str(e),file=sys.stderr,flush=True)
        sys.exit(2)
