"""A5 direct reuse: T05 create_frame/build_files, saved scores only, no waveforms."""
from __future__ import annotations
import argparse,csv,json,sys,traceback
from t09_common import (COHORTS,root_path,receipt,load_splits,read_csv,unique_map,
                        require,stable_write,sha_file,utc,score_fields,checksum_inputs)

def metadata_for_t05(splits):
    """Column mapping only; no statistical calculation or change to labels."""
    out={}
    for rid,r in splits.items():
        out[rid]=dict(record_id=rid,af_rule_AF=r['y_AF'],af_rule_AFAFL=r['y_ALL'],
                      sex=r['sex'],category_v2=r['category'])
    return out

def verify_scores(root,co):
    parts=load_splits(root,co);tag=co.lower();out=root/'outputs/T09'
    cal=read_csv(root/'outputs/T08'/f'scores_{tag}_calibration.csv',score_fields())
    test=read_csv(out/f'scores_{tag}_test.csv',score_fields())
    calmap=unique_map(cal);testmap=unique_map(test)
    require(set(calmap)==set(parts['calibration']) and set(testmap)==set(parts['test']),
            'SCORE_PARTITION_MISMATCH '+co)
    require(not(set(calmap)&set(testmap)),'SCORE_PARTITION_OVERLAP '+co)
    for subset,scoremap in (('calibration',calmap),('test',testmap)):
        for rid,sc in scoremap.items():
            require(sc['category_v2']==parts[subset][rid]['category'],'SCORE_CATEGORY_MISMATCH')
    flag=out/f'TEST_OPENED_{co}.flag'
    require(flag.is_file(),'TEST_OPENED_FLAG_MISSING '+co)
    lines=dict(x.split('=',1) for x in flag.read_text(encoding='ascii').splitlines() if '=' in x)
    require(lines.get('COHORT')==co and lines.get('TEST_REOPEN_FORBIDDEN')=='YES',
            'INVALID_TEST_OPENED_FLAG '+co)
    require(utc(lines['TEST_OPENED_UTC'])>utc(receipt(root)['freeze_utc']),'TEST_OPENED_BEFORE_FREEZE')
    return parts,calmap,testmap

def run(project,cohort,verify_only=False):
    co=cohort.upper();require(co in COHORTS,'COHORT_INVALID')
    root=root_path(project);locked=receipt(root);parts,calmap,testmap=verify_scores(root,co)
    sys.path.insert(0,str(root/'src'))
    from t05_statistics import create_frame,MODELS
    from t05_analyze import build_files
    import yaml
    config=yaml.safe_load((root/'configs/t04_models.yaml').read_text(encoding='utf-8-sig'))
    require(config['threshold_status']=='locked','THRESHOLDS_NOT_LOCKED')
    thresholds={k:float(config[f'{k.lower()}_threshold_logit']) for k in MODELS}
    # Config YAML is the parameter freeze; keep runtime values tied to it.
    cfg=yaml.safe_load((root/'configs/t09_analysis.yaml').read_text(encoding='utf-8'))
    require(cfg['bootstrap_replicates']==2000 and cfg['bootstrap_seed']==20261120 and
            cfg['budget_seed']==20261121 and cfg['budget_repeats']==200 and
            cfg['budget_sizes']==[50,100,200,500],'A5_PARAMETERS_CHANGED')
    cal=create_frame(metadata_for_t05(parts['calibration']),calmap)
    test=create_frame(metadata_for_t05(parts['test']),testmap)
    print(f'T09_A5_{co}_SAVED_SCORES_ONLY=YES CAL_N={len(cal)} TEST_N={len(test)}',flush=True)
    # T05.build_files includes all A5 Sections 1-6, bootstrap B=2000, budget and plots.
    blobs,invalid=build_files(cal,test,thresholds,replicates=cfg['bootstrap_replicates'],
                              budget_repeats=cfg['budget_repeats'])
    require(invalid<=20,'BOOTSTRAP_MORE_THAN_ONE_PERCENT_INVALID')
    out=root/'outputs/T09';tag=co.lower()
    for name,blob in sorted(blobs.items()):
        target=out/(tag+'_'+name)
        require(target.parent==out,'UNSAFE_BLOB_NAME')
        status=stable_write(target,blob,verify_only=verify_only)
        print(f'T09_A5_FILE={target.name} status={status} sha256={sha_file(target)}',flush=True)
    require(checksum_inputs(root)==locked['hashes'],'FROZEN_INPUT_DRIFT')
    print(f'T09_A5_{co}_'+('IDENTICAL_PASS' if verify_only else 'PASS')+f' invalid={invalid}',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',required=True)
    p.add_argument('--cohort',required=True,choices=COHORTS)
    p.add_argument('--verify-only',action='store_true');a=p.parse_args()
    try:run(a.project_root,a.cohort,a.verify_only)
    except Exception as e:print('T09_ANALYZE_FAIL='+str(e),file=sys.stderr,flush=True);traceback.print_exc();sys.exit(2)
