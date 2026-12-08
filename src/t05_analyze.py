"""A5 pre-registered analyses from saved calibration/test scores. Never reads test waveforms."""
from __future__ import annotations
import argparse,collections,json,sys,time
from pathlib import Path
import numpy as np
from t05_common import (verify_inputs,test_id_list,ensure_receipt,verify_score_partition,
                        sha_file,csv_rows,csv_blob,stable_write,finalize_manifest)
from t05_statistics import (create_frame,evaluate,MODELS,CELLS,BETWEEN_CELLS,SEXES,
                             InvalidResample,fit_linear,pnull_formula,brier,ci,val)
from t05_plot import calibration_bins,plot_png
from scipy.special import expit

PRIMARY_FIELDS=['model','metric','point_estimate','ci_low_95','ci_high_95','bootstrap_valid','bootstrap_invalid','confirmatory_criterion']

def load_saved_frames(root):
    calmeta,testmeta=verify_score_partition(root)
    calrows=csv_rows(root/'outputs/T04/scores_lsas_calibration.csv',('record_id','M3_AF_logit'))
    testrows=csv_rows(root/'outputs/T05/scores_lsas_test.csv',('record_id','M3_AF_logit'))
    a={r['record_id']:r for r in calrows};b={r['record_id']:r for r in testrows}
    if len(a)!=len(calrows) or len(b)!=len(testrows):raise RuntimeError('T05_SCORE_DUPLICATE_ID')
    if len(b)!=4895 or len(a)!=4895 or set(a)&set(b):raise RuntimeError('T05_SCORE_PARTITION_NOT_EXPECTED')
    if set(a)!=set(calmeta) or set(b)!=set(testmeta):raise RuntimeError('T05_SCORE_SET_NOT_MATCH_A4')
    for x,metadata in ((a,calmeta),(b,testmeta)):
        for rid,score in x.items():
            if score['batch_1']!=metadata[rid]['batch_1'] or score['category_v2']!=metadata[rid]['category_v2']:
                raise RuntimeError('T05_SCORE_METADATA_MISMATCH')
    return create_frame(calmeta,a),create_frame(testmeta,b)

def estimates_and_bootstrap(cal,test,thresholds,replicates=2000,seed=20261120,full=True):
    start=time.perf_counter()
    point,pred=evaluate(cal,test,thresholds,full_cell_diagnostics=full,sex=True)
    series={key:[] for key in point};reps=[];invalid=0
    rng=np.random.default_rng(seed)
    for k in range(1,replicates+1):
        # Exactly one RNG, used sequentially for independent cal/test resamples.
        ix_c=rng.integers(0,len(cal),size=len(cal));ix_t=rng.integers(0,len(test),size=len(test))
        row={'replicate':k,'status':'VALID','failure_reason':''}
        try:
            stats,_=evaluate(cal.take(ix_c),test.take(ix_t),thresholds,full_cell_diagnostics=full,sex=True)
            if not all(x in stats for x in point):raise InvalidResample('MISSING_REQUESTED_METRIC')
            for name in series:series[name].append(stats[name])
            for suffix in ('P_model','P_null','E','E_over_P_null'):
                row[suffix]=val(stats['M3.'+suffix])
            for c in CELLS:row[c+'_Brier']=val(stats['M3.'+c+'.brier'])
        except (InvalidResample,ValueError,FloatingPointError,OverflowError) as exc:
            invalid+=1;row['status']='INVALID';row['failure_reason']=str(exc)[:120]
            for name in series:series[name].append(float('nan'))
            for name in ('P_model','P_null','E','E_over_P_null'):
                row[name]='NA'
            for c in CELLS:row[c+'_Brier']='NA'
            if invalid/replicates>0.01:
                raise RuntimeError(f'T05_BOOTSTRAP_INVALID_MORE_THAN_1_PERCENT count={invalid} B={replicates}') from exc
        reps.append(row)
        if k%100==0:
            print(f'T05_BOOTSTRAP_PROGRESS={k}/{replicates} invalid={invalid} runtime_s={time.perf_counter()-start:.1f}',flush=True)
    print(f'T05_BOOTSTRAP_PASS B={replicates} valid={replicates-invalid} invalid={invalid}',flush=True)
    return point,pred,series,reps,invalid

def summary(key,point,series,n_valid,n_invalid):
    lo,hi=ci(series.get(key,[]))
    return {'metric':key,'point_estimate':val(point.get(key)),'ci_low_95':lo,'ci_high_95':hi,
            'bootstrap_valid':n_valid,'bootstrap_invalid':n_invalid}

def budget_analysis(cal,test,seed=20261121,repeats=200,budgets=(50,100,200,500)):
    rng=np.random.default_rng(seed);results=[]
    s_cal=cal.s['M3'];s_test=test.s['M3'];yall=test.y['ALL']
    for n in budgets:
        if n>len(cal):raise RuntimeError('T05_BUDGET_EXCEEDS_CALIBRATION_N')
        p_model=[];e=[];fail=collections.Counter()
        for _ in range(repeats):
            ix=rng.choice(len(cal),size=n,replace=False)
            yf=cal.y['AF'][ix];ya=cal.y['ALL'][ix]
            if len(np.unique(yf))!=2 or len(np.unique(ya))!=2:
                fail['CLASS_ABSENT']+=1;continue
            try:
                af_a,af_b=fit_linear(yf,s_cal[ix]);all_a,all_b=fit_linear(ya,s_cal[ix])
            except InvalidResample as ex:
                fail[str(ex)]+=1;continue
            qaf=expit(af_a+af_b*s_test);qall=expit(all_a+all_b*s_test)
            pm=brier(qaf,yall)-brier(qall,yall)
            p0=brier(np.full(len(test),np.mean(yf)),yall)-brier(np.full(len(test),np.mean(ya)),yall)
            p_model.append(pm);e.append(pm-p0)
        for metric,data in [('P_model',p_model),('E',e)]:
            lo,hi=ci(data)
            results.append({'budget_n':n,'repeats_requested':repeats,'repeats_valid':len(data),
                'repeats_skipped':repeats-len(data),'skipped_absent_class':fail['CLASS_ABSENT'],
                'skipped_fit_failure':sum(v for k,v in fail.items() if k!='CLASS_ABSENT'),
                'metric':metric,'mean':val(float(np.mean(data)) if data else float('nan')),
                'percentile_2p5':lo,'percentile_97p5':hi})
        print(f'T05_LABEL_BUDGET n={n} repeats={repeats} valid={len(e)} skipped={repeats-len(e)}',flush=True)
    return results

def build_files(cal,test,thresholds,replicates=2000,budget_repeats=200):
    point,preds,bootstrap,reps,invalid=estimates_and_bootstrap(cal,test,thresholds,replicates=replicates)
    n_valid=replicates-invalid
    def row(key,**extras):return {**summary(key,point,bootstrap,n_valid,invalid),**extras}
    primary=[];secondary=[];between=[];cells=[];intercept=[];source=[];sex=[]
    for model in MODELS:
        for metric in ('P_model','P_null','E','E_over_P_null'):
            key=f'{model}.{metric}';r=row(key,model=model,quantity=metric)
            if model=='M3':
                lo,hi=r['ci_low_95'],r['ci_high_95']
                r['confirmatory_criterion']=(
                    'CONFIRMED' if (metric=='E' and lo!='NA' and hi!='NA' and
                                    (float(lo)>0 or float(hi)<0)) else
                    ('NOT_CONFIRMED' if metric=='E' and lo!='NA' and hi!='NA' else 'NOT_APPLICABLE'))
                primary.append(r)
            else:secondary.append(r)
            key=f'{model}.IO.{metric}'
            intercept.append(row(key,model=model,variant='intercept_only',quantity=metric))
        for c,(fit_rule,rule) in CELLS.items():
            keys=['brier','test_cal_intercept','test_cal_slope',
                  'AUPRC','sensitivity','specificity','AFL_only_positive','AFL_only_negative']
            for metric in keys:
                cells.append(row(f'{model}.{c}.{metric}',model=model,cell=c,
                                 calibration_rule=fit_rule,test_rule=rule,
                                 quantity=metric,threshold_logit=val(thresholds[model])))
            intercept.append(row(f'{model}.{c}.intercept_only_brier',model=model,
                                 variant='intercept_only',cell=c,quantity='Brier'))
        for rule in ('AF','ALL'):
            source.append(row(f'{model}.SOURCE.{rule}.brier',model=model,test_rule=rule,
                              variant='source_only',quantity='Brier'))
    for k in ('M1','M2'):
        for c in BETWEEN_CELLS:
            key=f'D_M3_minus_{k}.{c}'
            between.append(row(key,model_a='M3',model_b=k,cell=c,quantity='Brier_difference'))
    for group in SEXES:
        for suffix in ('P_model','P_null','E','E_over_P_null'):
            key=f'SEX_{group}.M3.{suffix}'
            if key in point:sex.append(row(key,sex=group,N_test=int(sum(test.sex==group)),comparison='M3',quantity=suffix))
        for k in ('M1','M2'):
            for c in BETWEEN_CELLS:
                key=f'SEX_{group}.D_M3_minus_{k}.{c}'
                if key in point:sex.append(row(key,sex=group,N_test=int(sum(test.sex==group)),comparison='M3_minus_'+k,cell=c,
                                                quantity='Brier_difference'))
    budgets=budget_analysis(cal,test,repeats=budget_repeats)
    p=test.raw_prob['M3'];yaf=test.y['AF'];yall=test.y['ALL']
    aflo=test.category=='AFL_only'
    # Identity requires AF/AFL difference exclusively in AFL_only category.
    if not np.array_equal(yall-yaf,aflo.astype(int)):
        raise RuntimeError('T05_V1_DELTA_FORMULA_LABEL_GROUP_IDENTITY_FAIL')
    formula=float(np.sum(1-2*p[aflo])/len(test))
    observed=brier(p,yall)-brier(p,yaf)
    v1=[{'model':'M3','N_test':len(test),'N_AFL_only':int(sum(aflo)),
         'delta_formula':val(formula),'delta_observed':val(observed),
         'absolute_difference':val(abs(formula-observed))}]
    blobs={
      'primary_endpoint.csv':csv_blob(PRIMARY_FIELDS,primary),
      'bootstrap_replicates_m3.csv':csv_blob(['replicate','status','failure_reason','P_model','P_null','E','E_over_P_null']+
                                            [f'C{i}_Brier' for i in range(1,5)],reps),
      'secondary_models_endpoint.csv':csv_blob(['model','quantity']+PRIMARY_FIELDS[1:7],secondary),
      'between_model_brier.csv':csv_blob(['model_a','model_b','cell','quantity']+PRIMARY_FIELDS[1:7],between),
      'cell_metrics.csv':csv_blob(['model','cell','calibration_rule','test_rule','quantity','threshold_logit']+PRIMARY_FIELDS[1:7],cells),
      'intercept_only_variant.csv':csv_blob(['model','variant','cell','quantity']+PRIMARY_FIELDS[1:7],intercept),
      'source_only.csv':csv_blob(['model','variant','test_rule','quantity']+PRIMARY_FIELDS[1:7],source),
      'label_budget.csv':csv_blob(['budget_n','repeats_requested','repeats_valid','repeats_skipped',
          'skipped_absent_class','skipped_fit_failure','metric','mean','percentile_2p5','percentile_97p5'],budgets),
      'v1_consistency.csv':csv_blob(list(v1[0]),v1),
      'sex_subgroups_exploratory.csv':csv_blob(['sex','N_test','comparison','cell','quantity']+PRIMARY_FIELDS[1:7],sex)}
    for c,(fit_rule,test_rule) in CELLS.items():
        data=calibration_bins(preds['M3'][fit_rule],test.y[test_rule],count=10)
        for row0 in data:row0.update(model='M3',cell=c,calibration_rule=fit_rule,test_rule=test_rule)
        blobs[f'calibration_plot_m3_{c}.csv']=csv_blob(
          ['model','cell','calibration_rule','test_rule','bin','n','mean_pred','observed_rate'],data)
        blobs[f'calibration_plot_m3_{c}.png']=plot_png(data,c)
    print('T05_ANALYSIS_BLOBS_PREPARED='+str(len(blobs))+' bootstrap_invalid='+str(invalid),flush=True)
    return blobs,invalid

def run(project,verify_only=False):
    start=time.perf_counter()
    root,lock,source,source_sha=verify_inputs(project)
    ids,_=test_id_list(root)
    ensure_receipt(root,source,source_sha,ids,create=False)
    out=root/'outputs/T05'
    if not (out/'TEST_OPENED.flag').is_file() or not (out/'scores_lsas_test.csv').is_file():
        raise RuntimeError('T05_TEST_NOT_COMPLETELY_SCORED_REOPEN_FORBIDDEN')
    marker=(out/'TEST_OPENED.flag').read_text(encoding='ascii')
    if 'TEST_REOPEN_FORBIDDEN=YES' not in marker or 'TEST_OPENED_UTC=' not in marker:
        raise RuntimeError('T05_TEST_MARKER_INVALID')
    print('T05_SAVED_TEST_SCORES_ONLY=YES RAW_TEST_WAVEFORM_OPEN=NO',flush=True)
    cal,test=load_saved_frames(root)
    thresholds={k:float(lock[f'{k.lower()}_threshold_logit']) for k in MODELS}
    blobs,invalid=build_files(cal,test,thresholds)
    for name,content in sorted(blobs.items()):
        status=stable_write(out/name,content)
        print(f'T05_ANALYSIS_FILE={name} status={status} sha256={sha_file(out/name)}',flush=True)
    manifest=finalize_manifest(root,verify_only=verify_only)
    print('T05_ANALYSIS_FINISHED runtime_s='+f'{time.perf_counter()-start:.3f}'+' manifest='+manifest,flush=True)
    print('T05_FRESH_ANALYSIS_IDENTICAL_PASS' if verify_only else 'T05_ANALYSIS_PASS',flush=True)
    return 0

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',required=True);p.add_argument('--verify-only',action='store_true')
    a=p.parse_args()
    try:sys.exit(run(a.project_root,a.verify_only))
    except Exception as e:
        import traceback
        traceback.print_exc();print('T05_ANALYSIS_FAIL='+type(e).__name__+': '+str(e),file=sys.stderr,flush=True);sys.exit(2)
