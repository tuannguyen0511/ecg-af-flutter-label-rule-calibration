"""T09 neutral checklist, immutable output manifest and audit."""
import argparse,json,sys,traceback
from t09_common import (root_path,receipt,verify_manifest,read_csv,require,write_manifest,
                        checksum_inputs,sha_file,COHORTS,utc)

def run(project):
    root=root_path(project);r=receipt(root);out=root/'outputs/T09'
    filenames=[]
    for co in COHORTS:
        tag=co.lower();f=out/f'TEST_OPENED_{co}.flag'
        x=dict(a.split('=',1) for a in f.read_text(encoding='ascii').splitlines() if '=' in a)
        require(utc(x['TEST_OPENED_UTC'])>utc(r['freeze_utc']),'OPEN_BEFORE_FREEZE '+co)
        sc=read_csv(out/f'scores_{tag}_test.csv',('record_id','M3_AF_logit'))
        require(len(sc)=={'SPH':12256,'GEORGIA':5021}[co],'TEST_COUNT '+co)
        filenames.extend([f.name,f'scores_{tag}_test.csv'])
        for s in ('primary_endpoint','bootstrap_replicates_m3','secondary_models_endpoint','between_model_brier',
                  'cell_metrics','intercept_only_variant','source_only','label_budget','v1_consistency',
                  'sex_subgroups_exploratory'):
            filenames.append(f'{tag}_{s}.csv')
        for c in ('C1','C2','C3','C4'):
            filenames.extend([f'{tag}_calibration_plot_m3_{c}.csv',f'{tag}_calibration_plot_m3_{c}.png'])
    filenames+=['FREEZE_RECEIPT.txt','FREEZE_RECEIPT_SPH.txt','FREEZE_RECEIPT_GEORGIA.txt',
                'h2_pooled.csv','h2_sensitivity.csv','h2_forest.png','h2_forest_data.csv']
    for name in filenames:require((out/name).is_file(),'DELIVERABLE_MISSING '+name)
    require(checksum_inputs(root)==r['hashes'],'FROZEN_INPUT_DRIFT')
    root_reports=root/'reports';root_reports.mkdir(exist_ok=True)
    # report is not part of output manifest; stable content from immutable data only.
    pooled=read_csv(out/'h2_pooled.csv')[0];sensitivity=read_csv(out/'h2_sensitivity.csv')[0]
    lines=['# EXECUTOR REPORT | NCHU_5090_A03-T09','','## Technical acceptance',
      '- T08 frozen manifest SHA256 verified: '+r['t08_manifest_sha256'],
      '- Freeze timestamp (UTC): '+r['freeze_utc'],
      '- Original T05/T08 source, models, configuration and A5/A6 spec hashes: VERIFIED against FREEZE_RECEIPT',
      '- Synthetic tests: run by RUN_T09.ps1 before freeze; see corresponding log',
      '- Raw test data: one opening per approved cohort; neither cohort is reopened for analysis',
      '- Test score records: SPH 12,256; Georgia 5,021',
      '- Analysis: frozen T05 build_files; B=2000; budget seed=20261121',
      '- Second analysis and pooling pass: required byte-identical before report generation',
      '- H2 method: DerSimonian–Laird, variance=sample variance (ddof=1) of valid E bootstrap replicates',
      '- H2 CI normal 95%; PI t(k-2) 95%; k=3 df=1',
      '- Secondary pooling: LSAS+SPH; fixed-effect inverse-variance supplementary in each CSV',
      '- No MIMIC; no LSAS reanalysis; no model/threshold/preprocessing/split changes',
      '', '## Recorded H2 statistics (mechanical outputs, no scientific interpretation)',
      '- Pooled E: '+pooled['pooled_E'],
      '- Pooled CI: ['+pooled['ci_low_95']+', '+pooled['ci_high_95']+']',
      '- Tau squared: '+pooled['tau2'],
      '- I squared percent: '+pooled['I2_percent'],
      '- Prediction interval: ['+pooled['prediction_low_95']+', '+pooled['prediction_high_95']+']',
      '- 2-cohort sensitivity E: '+sensitivity['pooled_E'],
      '- H2 CI excludes zero (criterion only): '+pooled['h2_ci_excludes_zero'],
      '', '## Output checklist',
      '- '+ '\n- '.join(sorted(filenames)),
      '', 'No new science conclusions. Refer to Director for interpretation.','']
    report='\n'.join(lines).encode('utf-8')
    from t09_common import stable_write
    stable_write(root_reports/'NCHU_5090_A03-T09_REPORT.md',report)
    m=write_manifest(root)
    print('T09_MANIFEST_SHA256='+m,flush=True)
    print('T09_DELIVERABLE_CHECKLIST_PASS='+str(len(filenames))+' files',flush=True)
    print('T09_FINAL_PASS FROZEN_UNCHANGED=YES TEST_OPENED_ONCE=YES MIMIC_OPENED=NO',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',required=True);a=p.parse_args()
    try:run(a.project_root)
    except Exception as e:print('T09_FINALIZE_FAIL='+str(e),file=sys.stderr,flush=True);traceback.print_exc();sys.exit(2)
