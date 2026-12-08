"""T07 reproducible record, patient, group, exact-duplicate, and eligibility counts."""
from __future__ import annotations
import collections,math,re
from pathlib import Path
from t07_common import read_csv

def compute_statistics(rows):
 by=collections.defaultdict(list)
 for row in rows:by[row['dataset']].append(row)
 result=[];age_sex=[];patient_groups=[];patients=[];bygroup=[];hist=[]
 for ds in sorted(by):
  sub=by[ds]
  cats=collections.Counter(r['category'] for r in sub)
  if sum(cats.values())!=len(sub):raise RuntimeError('T07_CATEGORY_TOTAL_MISMATCH '+ds)
  keys={'AF_only','AFL_only','both','neither','unreadable'}
  if set(cats)-keys:raise RuntimeError('T07_INVALID_CATEGORY '+ds)
  pids=collections.defaultdict(list)
  for r in sub:
   if r['patient_id']:pids[r['patient_id']].append(r)
  complete=len(pids)>0 and sum(map(len,pids.values()))==len(sub)
  vals={'dataset':ds,'N_records':len(sub),'N_patients':len(pids) if complete else 'NOT_REPORTED',
        'patient_id_completeness':'COMPLETE' if complete else 'PARTIAL_OR_NOT_REPORTED',
        'AF_only':cats['AF_only'],'AFL_only':cats['AFL_only'],'both':cats['both'],
        'neither':cats['neither'],'unreadable':cats['unreadable'],
        'AF_code_present':sum(int(r['af']) for r in sub),'AFL_code_present':sum(int(r['afl']) for r in sub),
        'sampling_rate_distribution':format_counts(r['fs_hz'] for r in sub),
        'duration_s_distribution':format_counts(r['duration_s'] for r in sub),
        'lead_count_distribution':format_counts(r['n_leads'] for r in sub),
        'signal_hash_assessed':sum(bool(r['signal_sha256']) for r in sub),
        'machine_label_arm':'MACHINE_LABEL' if ds=='MIMIC_IV_ECG' else ''}
  result.append(vals)
  for dim in ('age_group','sex','fs_hz','n_leads','duration_s'):
   for val,n in sorted(collections.Counter(r[dim] or 'MISSING' for r in sub).items()):
    age_sex.append({'dataset':ds,'dimension':dim,'value':val,'records':n})
  for pid,items in sorted(pids.items()):
   patients.append({'dataset':ds,'patient_id':pid,'n_records':len(items),
      'any_AF':int(any(int(x['af']) for x in items)),
      'any_AFL':int(any(int(x['afl']) for x in items)),
      'any_both':int(any(int(x['af']) and int(x['afl']) for x in items)),
      'n_unreadable':sum(int(x['unreadable']) for x in items)})
  for n,cnt in sorted(collections.Counter(len(v) for v in pids.values()).items()):
   hist.append({'dataset':ds,'records_per_patient':n,'n_patients':cnt})
  for dim in ('source_folder','id_block_1000','site','acquisition_year'):
   grp=collections.defaultdict(list)
   for item in sub:grp[item[dim] or 'NOT_REPORTED'].append(item)
   for val,items in sorted(grp.items()):
    n=len(items);af=sum(int(r['af']) for r in items);afl=sum(int(r['afl']) for r in items)
    bygroup.append({'dataset':ds,'dimension':dim,'group_value':val,'n_records':n,
        'n_AF':af,'n_AFL':afl,'share_AF':f'{af/n:.9f}','share_AFL':f'{afl/n:.9f}',
        'flag_AFL_share_over_50pct':int(afl/n>0.5),
        'flag_AF_zero_AFL_count_over_50':int(af==0 and afl>50)})
  print('T07_COUNTS_SUM_TO_N=PASS dataset='+ds+' N='+str(len(sub)),flush=True)
 return result,age_sex,patients,hist,bygroup

def format_counts(values):
 cnt=collections.Counter(str(x) if x!='' else 'NOT_REPORTED' for x in values)
 # no fake aggregation; stable per value.
 return '|'.join(k+':'+str(v) for k,v in sorted(cnt.items()))

def duplicate_audit(newrows,prior_hashes):
 grouped=collections.defaultdict(list)
 for r in newrows:
  sha=r['signal_sha256']
  if sha:grouped[sha].append({'dataset':r['dataset'],'record_id':r['record_id'],'origin':'T07'})
 for old in prior_hashes:
  sha=old.get('sha256','').lower()
  if sha:
   grouped[sha].append({'dataset':'T01_'+old.get('dataset',''),
            'record_id':old.get('record_id',''),'origin':'T01','variant':old.get('variant','')})
 duplicates=[];seen={};matched=set();within=set()
 for sha,items in sorted(grouped.items()):
  if len(items)<2:continue
  news=[r for r in items if r['origin']=='T07']
  olds=[r for r in items if r['origin']=='T01']
  if not news:continue  # prior-prior collisions are outside scope
  external=len(olds)>0
  for r in news:
   if external:matched.add((r['dataset'],r['record_id']))
  byds=collections.defaultdict(list)
  for x in news:byds[x['dataset']].append(x)
  # Eligibility removes all T01 cross-matches and all subsequent new-source
  # duplicates, even when a fingerprint crosses two newly acquired cohorts.
  ordered=sorted(news,key=lambda y:(y['dataset'],y['record_id']))
  for duplicate in ordered[1:]:within.add((duplicate['dataset'],duplicate['record_id']))
  for item in sorted(items,key=lambda x:(x['origin'],x['dataset'],x['record_id'],x.get('variant',''))):
   duplicates.append({'sha256':sha,'group_size':len(items),'cross_to_T01':int(external),
       'dataset':item['dataset'],'record_id':item['record_id'],'origin':item['origin'],
       'variant':item.get('variant',''),'cross_T07_cohort':int(len(byds)>1)})
  seen[sha]=len(items)
 return duplicates,matched,within,{'duplicate_groups_touching_T07':len(seen),
   'new_records_matching_T01':len(matched),'new_records_flagged_for_dedup_after_T01_priority':len(within),
   'reference_scope':'Existing T01 hashes only. No PTB-XL/LSAS test waveform or record opened.'}

def eligibility(rows,matched,within):
 by=collections.defaultdict(list)
 for r in rows:by[r['dataset']].append(r)
 out=[]
 for ds in sorted(by):
  r=by[ds]
  eligible=[x for x in r if x['age_group']=='age_ge_18' and
        (ds,x['record_id']) not in matched and (ds,x['record_id']) not in within]
  complete=all(bool(x['patient_id']) for x in eligible)
  patients=collections.defaultdict(list)
  for x in eligible:
   if x['patient_id']:patients[x['patient_id']].append(x)
  age_missing=sum(x['age_group']=='missing' for x in r)
  below18=sum(x['age_group']=='age_lt_18' for x in r)
  excluded_duplicates=sum((ds,x['record_id']) in matched or (ds,x['record_id']) in within for x in r)
  record_af=sum(int(x['af']) for x in eligible);record_afl=sum(int(x['afl']) for x in eligible)
  if complete:
   paf=sum(any(int(x['af']) for x in ls) for ls in patients.values())
   pafl=sum(any(int(x['afl']) for x in ls) for ls in patients.values())
   person_n=len(patients);per_split=pafl//2
  else:
   paf=pafl=person_n=per_split='NOT_AVAILABLE_NO_COMPLETE_PATIENT_IDS'
  out.append({'dataset':ds,'N_initial_records':len(r),'n_excluded_under18':below18,
   'n_excluded_missing_age':age_missing,'n_duplicate_records_flagged':excluded_duplicates,
   'n_eligible_records':len(eligible),'n_eligible_records_AF':record_af,'n_eligible_records_AFL':record_afl,
   'N_eligible_persons':person_n,'AF_positive_persons':paf,'AFL_positive_persons':pafl,
   'expected_AFL_persons_per_50_50_split_floor':per_split,
   'dedup_rule':'Drop new matches to T01; otherwise keep smallest (dataset,record_id) globally for each SHA, with no source records deleted',
   'readable_filter':'NO_QC_BASED_EXCLUSION'})
 return out
