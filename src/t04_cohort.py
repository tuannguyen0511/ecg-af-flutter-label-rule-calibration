"""Deterministic A4 LSAS cohort metadata and split only; no WFDB reads."""
from __future__ import annotations
import argparse,json,time,sys
from collections import Counter,defaultdict
from pathlib import Path
from t04_common import *

EXPECTED={'N':9790,'AF_only':1764,'AFL_only':444,'cal_AF_only':882,'cal_AFL_only':222,
          'test_AF_only':882,'test_AFL_only':222}

def batch_group(x):
    raw=str(x).strip()
    if not re.fullmatch(r'\d{2}',raw):raise RuntimeError('BATCH_1_NOT_TWO_DIGITS '+raw)
    n=int(raw)
    if 1<=n<=10:return 'a4_primary'
    if 11<=n<=46:return 'a4_audit'
    raise RuntimeError('BATCH_1_OUT_OF_SCOPE '+raw)

def split_groups(rows):
    groups=defaultdict(list)
    for r in rows:
        if r['category_v2'] not in CATEGORIES:raise RuntimeError('INVALID_CATEGORY '+r['category_v2'])
        groups[r['category_v2']].append(r['record_id'])
    out={}
    for category,ids in groups.items():
        ordered=sorted(ids,key=lambda rid:(split_hash(rid),rid))
        middle=len(ordered)//2
        out.update({rid:'calibration' for rid in ordered[:middle]})
        out.update({rid:'test' for rid in ordered[middle:]})
        if abs(sum(x in out and out[x]=='calibration' for x in ids)-sum(x in out and out[x]=='test' for x in ids))>1:
            raise RuntimeError('SPLIT_STRATUM_IMBALANCE '+category)
    if len(out)!=len(rows):raise RuntimeError('NON_UNIQUE_SPLIT_IDS')
    return out

def assemble(t03,t02):
    old={r['record_id']:r for r in t03}
    if len(old)!=45152:raise RuntimeError('T03_SPLIT_INPUT_ROWS_NOT_45152')
    mapped={r['record_id']:r for r in t02}
    if len(mapped)!=45152 or set(mapped)!=set(old):raise RuntimeError('T02_T03_RECORD_ID_DISAGREEMENT')
    selected=[];missing_batches=[]
    for rid,r in old.items():
        if r.get('set_primary')!='1':continue
        s=mapped[rid];group=batch_group(s.get('batch_1',''))
        if s.get('category_v2')!=r.get('category_v2') or int(s.get('af_code_present','0'))!=int(r.get('af_rule_AF','0')):
            raise RuntimeError('T02_T03_LABEL_MISMATCH '+rid)
        if s['category_v2']=='unreadable':raise RuntimeError('READABLE_PRIMARY_CONFLICT '+rid)
        selected.append({'record_id':rid,'set_type':group,'batch_1':s['batch_1'],'batch_2':s.get('batch_2',''),
                         'category_v2':s['category_v2'],'age':s.get('age',''),'sex':s.get('sex',''),
                         'af_rule_AF':r['af_rule_AF'],'af_rule_AFAFL':r['af_rule_AFAFL']})
    pri=[r for r in selected if r['set_type']=='a4_primary']
    audit=[r for r in selected if r['set_type']=='a4_audit']
    splits=split_groups(pri)
    for r in selected:r['split_a4']=splits.get(r['record_id'],'')
    # Full T03 primary must decompose into A4 primary and A4 audit without overlapping.
    if len(pri)+len(audit)!=sum(r['set_primary']=='1' for r in t03):raise RuntimeError('A4_COHORT_COVERAGE_FAIL')
    if set(splits)&set(x['record_id'] for x in audit):raise RuntimeError('A4_AUDIT_IN_SPLIT')
    if any(r['split_a4'] not in ('calibration','test') for r in pri):raise RuntimeError('A4_SPLIT_UNASSIGNED')
    if any(r['split_a4'] for r in audit):raise RuntimeError('A4_AUDIT_ASSIGNED_SPLIT')
    selected.sort(key=lambda r:r['record_id'])
    return pri,audit,selected

def describe(rows):
    c=Counter(r['category_v2'] for r in rows)
    return {'N':len(rows),**{cat:c[cat] for cat in CATEGORIES},
            'n_AF':sum(int(r['af_rule_AF']) for r in rows),
            'n_AFAFL':sum(int(r['af_rule_AFAFL']) for r in rows)}

def cohort_blobs(pri,audit,selected):
    calibration=[r for r in pri if r['split_a4']=='calibration']
    test=[r for r in pri if r['split_a4']=='test']
    expected_actual={'N':len(pri),'AF_only':describe(pri)['AF_only'],'AFL_only':describe(pri)['AFL_only'],
                     'cal_AF_only':describe(calibration)['AF_only'],'cal_AFL_only':describe(calibration)['AFL_only'],
                     'test_AF_only':describe(test)['AF_only'],'test_AFL_only':describe(test)['AFL_only']}
    for k,v in EXPECTED.items():
        print('T04_EXPECTED_RECOUNT '+k+' expected='+str(v)+' observed='+str(expected_actual[k])+ ' match='+str(v==expected_actual[k]),flush=True)
    flow=[dict(step=0,rule='T03_primary',**describe(selected)),
          dict(step=1,rule='batch_01_to_10_A4_primary',**describe(pri)),
          dict(step=2,rule='batch_11_to_46_A4_audit',**describe(audit))]
    sc=[dict(set_type=st,split=sp,**describe(rows)) for st,sp,rows in
        [('a4_primary','full',pri),('a4_primary','calibration',calibration),('a4_primary','test',test),('a4_audit','no_split',audit)]]
    null=[dict(subset=name,**pnull(rows)) for name,rows in [('A4_full',pri),('A4_calibration',calibration),('A4_test',test)]]
    specs={
      'a4_split_manifest.csv':(['record_id','set_type','batch_1','batch_2','category_v2','age','sex','af_rule_AF','af_rule_AFAFL','split_a4'],selected),
      'a4_cohort_flow.csv':(['step','rule','N']+list(CATEGORIES)+['n_AF','n_AFAFL'],flow),
      'a4_split_counts.csv':(['set_type','split','N']+list(CATEGORIES)+['n_AF','n_AFAFL'],sc),
      'p_null_a4.csv':(['subset','N','n_AF','n_AFAFL','pi_AF','pi_ALL',PFORM],null)
    }
    print('T04_COHORT_COUNTS='+json.dumps({'primary':describe(pri),'audit':describe(audit),'calibration':describe(calibration),'test':describe(test)},sort_keys=True),flush=True)
    return {name:csv_bytes(*spec) for name,spec in specs.items()},expected_actual

def run(project_root,fresh=False,preflight=False):
    t=time.perf_counter();root,_,refs=current_project(project_root)
    if preflight:return 0
    a=read_csv(root/'outputs/T03/lsas_split_manifest.csv',('record_id','set_primary','category_v2','af_rule_AF','af_rule_AFAFL'))
    b=read_csv(root/'outputs/T02/lsas_labels_v2.csv',('record_id','batch_1','category_v2','af_code_present','source_header'))
    pri,audit,selected=assemble(a,b)
    blobs,actual=cohort_blobs(pri,audit,selected)
    folder=root/'outputs/T04'
    # Part 1 creates only its four CSVs. The full MANIFEST.sha256 is written after all stages.
    if not fresh:folder.mkdir(parents=True,exist_ok=True)
    for name,blob in sorted(blobs.items()):
        if fresh and not (folder/name).exists():raise RuntimeError('COHORT_FRESH_CSV_MISSING '+name)
        print('T04_COHORT_'+safe_write(folder/name,blob)+'='+name,flush=True)
    print('T04_COHORT_CSV_SHA256='+json.dumps({k:sha_raw(v) for k,v in blobs.items()},sort_keys=True),flush=True)
    print('T04_COHORT_RUNTIME_S='+f'{time.perf_counter()-t:.3f}'+' peak_rss_mb='+str(peak_mb()),flush=True)
    print('T04_COHORT_LOCK_PASS',flush=True)
    return 0 if actual==EXPECTED else 4

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',required=True)
    p.add_argument('--fresh',action='store_true');p.add_argument('--preflight',action='store_true');a=p.parse_args()
    try:sys.exit(run(a.project_root,a.fresh,a.preflight))
    except Exception as e:print('T04_COHORT_FAIL='+type(e).__name__+': '+str(e),file=sys.stderr,flush=True);sys.exit(2)
