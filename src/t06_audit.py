"""Pre-specified A4 code-semantics audit. Only T04 calibration/audit score CSVs are read."""
from __future__ import annotations
import io,math,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from t06_common import read_csv,csv_bytes

GROUPS=('G1','G2','G3','G4','G5')
MODELS=('M1','M2','M3')
PAIRS_AF=(('G1','G2'),('G1','G3'),('G2','G3'),('G3','G5'))
PAIRS_AFLT=(('G2','G1'),('G2','G3'))
CODE_AF='164889003';CODE_AFL='164890007'

def codes(row):return {x.strip() for x in row['dx_codes'].split('|') if x.strip()}

def group_of(row,split):
    b=row['batch_1']
    if len(b)!=2 or not b.isdecimal():raise RuntimeError('T06_BATCH_NOT_2DIGIT '+b)
    n=int(b);dx=codes(row);category=row['category_v2']
    if split=='calibration' and 1<=n<=10:
        if category=='AF_only' and CODE_AF in dx:return 'G1'
        if CODE_AFL in dx:return 'G2'
        if category=='neither':return 'G4'
    elif split=='audit' and 11<=n<=46:
        if 11<=n<=21 and CODE_AFL in dx:return 'G3'
        if category=='neither':return 'G5'
    return None

def load_part1(root):
    """NEVER open outputs/T05/scores_lsas_test.csv or waveform files."""
    import csv
    # Only read A4 test ID and partition fields in order to enforce exclusion.
    # Test labels and all test scores are never materialized in Part 1.
    cal={};test_ids=set();audit={};all_ids=set()
    with (root/'outputs/T04/a4_split_manifest.csv').open(encoding='utf-8-sig',newline='') as fh:
        r=csv.DictReader(fh)
        if not {'record_id','set_type','split_a4','category_v2','batch_1'}.issubset(r.fieldnames or []):
            raise RuntimeError('T06_A4_MANIFEST_SCHEMA_MISSING')
        for item in r:
            rid=item['record_id']
            if rid in all_ids:raise RuntimeError('T06_DUPLICATE_A4_IDS')
            all_ids.add(rid)
            role=item['set_type'];sp=item['split_a4']
            if role=='a4_primary' and sp=='test':
                test_ids.add(rid)
                continue  # DO NOT retain any A4 test label or metadata row
            if role=='a4_primary' and sp=='calibration':cal[rid]=item
            elif role=='a4_audit' and sp=='':audit[rid]=item
            else:raise RuntimeError('T06_A4_ROLE_NOT_RECOGNIZED')
    if len(cal)!=4895 or len(test_ids)!=4895 or set(cal)&test_ids or (set(cal)|test_ids)&set(audit):
        raise RuntimeError('T06_A4_PARTITIONS_INVALID')
    allowed_ids=set(cal)|set(audit)
    all_labels={}
    with (root/'outputs/T02/lsas_labels_v2.csv').open(encoding='utf-8-sig',newline='') as fh:
        r=csv.DictReader(fh)
        if not {'record_id','dx_codes','category_v2','batch_1'}.issubset(r.fieldnames or []):
            raise RuntimeError('T06_T02_LABEL_SCHEMA_MISSING')
        for item in r:
            rid=item['record_id']
            if rid not in allowed_ids:
                continue # A4 test and all non-analysis-set labels excluded before materialization
            if rid in test_ids or rid in all_labels:raise RuntimeError('T06_LABEL_LEAK_OR_DUPLICATE_ID')
            all_labels[rid]=item
    if set(all_labels)!=allowed_ids:raise RuntimeError('T06_T02_ALLOWED_LABELS_INCOMPLETE')
    records={};source_sets={}
    for role,name,allowed in (('calibration','scores_lsas_calibration.csv',cal),('audit','scores_lsas_audit.csv',audit)):
        _,scores=read_csv(root/'outputs/T04'/name,('record_id','batch_1','category_v2','M3_AF_logit','M3_AFLT_logit'))
        ids={r['record_id'] for r in scores}
        if len(ids)!=len(scores) or ids!=set(allowed):
            raise RuntimeError('T06_SCORE_PARTITION_MISMATCH '+role)
        if ids&test_ids:raise RuntimeError('T06_A4_TEST_ID_ENTERED_PART1')
        source_sets[role]=len(ids)
        for score in scores:
            rid=score['record_id'];lab=all_labels.get(rid)
            if lab is None:raise RuntimeError('T06_MISSING_T02_ID '+rid)
            if any(lab[c]!=score[c] or lab[c]!=allowed[rid][c] for c in ('batch_1','category_v2')):
                raise RuntimeError('T06_SCORE_LABEL_MISMATCH '+rid)
            if (role=='calibration' and not (1<=int(lab['batch_1'])<=10)) or (role=='audit' and not (11<=int(lab['batch_1'])<=46)):
                raise RuntimeError('T06_BATCH_OUT_OF_SET')
            values={k:float(score[k+'_logit']) for k in ('M1_AF','M2_AF','M3_AF','M3_AFLT')}
            if not all(math.isfinite(v) for v in values.values()):raise RuntimeError('T06_NONFINITE_SCORE '+rid)
            records[rid]=(role,lab,values)
    if len(records)!=len(cal)+len(audit) or set(records)&test_ids:
        raise RuntimeError('T06_TEST_LEAK_OR_MISSING_SCORE')
    print('T06_PART1_SEAL_PASS calibration='+str(source_sets['calibration'])+' audit='+str(source_sets['audit'])+' test_ids_excluded='+str(len(test_ids)),flush=True)
    return records,test_ids

def f(x):return 'NA' if x is None or not np.isfinite(x) else format(float(x),'.12g')

def auc(pos,neg):
    """P(score_pos > score_neg) + 0.5 P(equal), exact Mann-Whitney AUC."""
    p=np.asarray(pos,dtype=np.float64);n=np.asarray(neg,dtype=np.float64)
    if not len(p) or not len(n) or not np.isfinite(p).all() or not np.isfinite(n).all():
        raise RuntimeError('T06_AUC_INVALID_GROUP')
    n=np.sort(n)
    left=np.searchsorted(n,p,side='left')
    right=np.searchsorted(n,p,side='right')
    return float((np.sum(left,dtype=np.float64)+0.5*np.sum(right-left,dtype=np.float64))/(len(p)*len(n)))

def bootstrap_auc(pos,neg,rng,b=2000):
    a=np.asarray(pos,dtype=np.float64);c=np.asarray(neg,dtype=np.float64)
    base=auc(a,c);reps=np.empty(b,dtype=np.float64)
    for i in range(b):
        ai=rng.integers(0,len(a),size=len(a));bi=rng.integers(0,len(c),size=len(c))
        reps[i]=auc(a[ai],c[bi])
    lo,hi=np.percentile(reps,[2.5,97.5],method='linear')
    return base,float(lo),float(hi)

def make_blobs(records,thresholds,bootstrap_n=2000,seed=20261122):
    bygroup={g:[] for g in GROUPS}
    grouped_scores=[];batches=defaultdict(list)
    for rid,(role,lab,vals) in sorted(records.items()):
        group=group_of(lab,role)
        if group:
            bygroup[group].append(vals)
            grouped_scores.append({'group':group,'M3_AF_logit':f(vals['M3_AF']),'M3_AFLT_logit':f(vals['M3_AFLT'])})
        batch=lab['batch_1']
        if 1<=int(batch)<=21:batches[batch].append((lab,vals))
    if any(not bygroup[g] for g in GROUPS):raise RuntimeError('T06_EMPTY_AUDIT_GROUP '+str({g:len(bygroup[g]) for g in GROUPS}))
    results=[]
    for g in GROUPS:
        for model in MODELS:
            for metric in (['AF','AFLT'] if model=='M3' else ['AF']):
                key=f'{model}_{metric}';v=np.asarray([r[key] for r in bygroup[g]])
                q1,median,q3=np.percentile(v,[25,50,75],method='linear')
                if metric=='AF':
                    threshold=f(thresholds[model]);frac=f(float(np.mean(v>=thresholds[model])))
                else:
                    # Only AF thresholds were frozen in T04. Do not invent an AFLT threshold.
                    threshold='NA';frac='NA'
                results.append({'group':g,'model':model,'logit_type':metric,'n':len(v),
                                'median':f(median),'q1':f(q1),'q3':f(q3),'IQR':f(q3-q1),
                                'locked_raw_threshold_logit':threshold,'fraction_ge_locked_threshold':frac})
    audit_cols=['group','model','logit_type','n','median','q1','q3','IQR','locked_raw_threshold_logit','fraction_ge_locked_threshold']
    rng=np.random.default_rng(seed);auc_rows=[];calculated={}
    for metric,pairs in (('AF',PAIRS_AF),('AFLT',PAIRS_AFLT)):
        for positive,negative in pairs:
            pos=[x[f'M3_{metric}'] for x in bygroup[positive]]
            neg=[x[f'M3_{metric}'] for x in bygroup[negative]]
            point,lo,hi=bootstrap_auc(pos,neg,rng,b=bootstrap_n)
            auc_rows.append({'logit_type':metric,'positive_group':positive,'negative_group':negative,
                             'n_positive':len(pos),'n_negative':len(neg),
                             'AUROC':f(point),'ci_low_95':f(lo),'ci_high_95':f(hi),
                             'bootstrap_replicates':bootstrap_n})
            calculated[(metric,positive,negative)]=point
            print(f'T06_AUDIT_PAIRWISE_AUC type={metric} positive={positive} negative={negative} AUROC={f(point)} CI=[{f(lo)},{f(hi)}]',flush=True)
    auc_cols=['logit_type','positive_group','negative_group','n_positive','n_negative','AUROC','ci_low_95','ci_high_95','bootstrap_replicates']
    by_batch=[]
    for b in range(1,22):
        key=f'{b:02d}';items=batches[key]
        af=sum(CODE_AF in codes(meta) for meta,v in items)
        afl_items=[v['M3_AF'] for meta,v in items if CODE_AFL in codes(meta)]
        by_batch.append({'batch_1':key,'n':len(items),'n_164889003':af,'n_164890007':len(afl_items),
                         'median_M3_AF_logit_164890007':f(np.median(afl_items)) if afl_items else 'NA'})
    batch_cols=['batch_1','n','n_164889003','n_164890007','median_M3_AF_logit_164890007']
    expected=[('G1',2.94),('G2',0.43),('G3',2.37)]
    checks=[]
    for grp,goal in expected:
        observed=float(np.median([x['M3_AF'] for x in bygroup[grp]]))
        checks.append({'metric':f'M3_AF_median_{grp}','expected':f(goal),'observed':f(observed),
                       'abs_difference':f(abs(observed-goal)),'difference_gt_0p005':int(abs(observed-goal)>0.005)})
    for group1,group2,target in [('G1','G2',0.779),('G1','G3',0.578),('G3','G2',0.692)]:
        # Requested pair is G2 positive vs G3; Director reference is G3 vs G2.
        point=calculated[('AF',group1,group2)] if ('AF',group1,group2) in calculated else 1-calculated[('AF',group2,group1)]
        checks.append({'metric':f'AUROC_M3_AF_{group1}_vs_{group2}','expected':f(target),'observed':f(point),
                       'abs_difference':f(abs(point-target)),'difference_gt_0p005':int(abs(point-target)>0.005)})
    for row in checks:
        if row['difference_gt_0p005']:
            print('T06_DIRECTOR_EXPECTED_DIFFERENCE_GT_0p005 '+json.dumps(row,sort_keys=True),flush=True)
    blobs={
      'a4_audit_group_summary.csv':csv_bytes(audit_cols,results),
      'a4_audit_pairwise_auroc.csv':csv_bytes(auc_cols,auc_rows),
      'a4_audit_batch_table.csv':csv_bytes(batch_cols,by_batch),
      'a4_audit_expected_comparison.csv':csv_bytes(['metric','expected','observed','abs_difference','difference_gt_0p005'],checks),
      'figure_a4_audit_group_scores_data.csv':csv_bytes(['group','M3_AF_logit','M3_AFLT_logit'],grouped_scores),
      'figure_a4_audit_batch_medians_data.csv':csv_bytes(batch_cols,by_batch)}
    return blobs,bygroup,by_batch
