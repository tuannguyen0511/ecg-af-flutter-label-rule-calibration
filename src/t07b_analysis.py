"""Counts-only QC, duplicate, native-duration and T07-compatible eligibility tables."""
from __future__ import annotations
import collections, math
from t07b_common import csv_rows

ELIG_COLS=['dataset','N_initial_records','n_excluded_under18','n_excluded_missing_age',
 'n_duplicate_records_flagged','n_eligible_records','n_eligible_records_AF','n_eligible_records_AFL',
 'N_eligible_persons','AF_positive_persons','AFL_positive_persons',
 'expected_AFL_persons_per_50_50_split_floor','dedup_rule','readable_filter']
DUP_COLS=['sha256','hash_scheme','group_size','dataset','record_id','reference_origin','cross_to_T01','cross_to_CinC','comparable_to_T01']
DUR_COLS=['dataset','fs_hz','n_samples','duration_s','n_records','n_AF','n_AFL',
 'n_native_ge_10s','n_eligible_ge_10s','n_eligible_ge_10s_AF','n_eligible_ge_10s_AFL']
SUM_COLS=['dataset','N_records','readable','unreadable','n_nan_records','n_flat_lead_records',
 'n_clipping_records','lead_order_match','lead_order_mismatch','lead_order_not_documented',
 'units_documented','units_not_documented','hash_t01_comparable','hash_t01_not_comparable']

def _ids(rows):return {(x['dataset'],x['record_id']) for x in rows}

def all_t07_cinc(root):
 base=root/'outputs/T07'
 out=[]
 for arm in ('cpsc_2018','cpsc_2018_extra','georgia'):
  for x in csv_rows(base/('labels_cinc_'+arm+'.csv')):out.append(x)
 return out

def duplicate_sets(sphqc,all_cinc,prior):
 """T07 global tie priority, T01 before every T07 source; no original records deleted."""
 group=collections.defaultdict(list);refs=collections.defaultdict(list)
 for x in prior:
  s=x.get('sha256','').lower()
  if s:refs[s].append(x)
 for x in all_cinc:
  s=x.get('signal_sha256','').lower()
  if s:group[('DIGITAL',s)].append((x['dataset'],x['record_id']))
 for x in sphqc:
  s=x['sha256_t01_digital']
  if s:group[('DIGITAL',s)].append(('SPH',x['record_id']))
  elif x['sha256_raw_array_v1']:group[('SPH_RAW_ONLY',x['sha256_raw_array_v1'])].append(('SPH',x['record_id']))
 duplicates=[];bad=set();raw_within=0;comp_groups=0;cross_t01=0;cross_cinc=0
 for (scheme,sha),ids in sorted(group.items()):
  ref=refs.get(sha,[]) if scheme=='DIGITAL' else []
  if not ref and len(ids)<2:continue
  ids=sorted(ids);hasc=any(ds.startswith('CinC_') for ds,rid in ids)
  total=len(ids)+len(ref)
  if scheme=='DIGITAL':comp_groups+=1
  else:raw_within+=1
  if ref:cross_t01+=sum(ds=='SPH' for ds,rid in ids)
  if hasc and any(ds=='SPH' for ds,rid in ids):cross_cinc+=sum(ds=='SPH' for ds,rid in ids)
  if ref:bad.update(ids)
  else:bad.update(ids[1:])
  for x in ref:
   duplicates.append({'sha256':sha,'hash_scheme':scheme,'group_size':total,
      'dataset':'T01_'+x.get('dataset',''),'record_id':x.get('record_id',''),
      'reference_origin':'T01','cross_to_T01':int(bool(ref)),'cross_to_CinC':int(hasc),
      'comparable_to_T01':'YES'})
  for ds,rid in ids:
   duplicates.append({'sha256':sha,'hash_scheme':scheme,'group_size':total,
      'dataset':ds,'record_id':rid,'reference_origin':'T07B' if ds=='SPH' else 'T07',
      'cross_to_T01':int(bool(ref)),'cross_to_CinC':int(hasc),
      'comparable_to_T01':'YES' if scheme=='DIGITAL' else 'NO'})
 stats={'duplicate_groups_digital':comp_groups,'duplicate_groups_sph_raw_only':raw_within,
       'sph_matches_to_T01':cross_t01,'sph_matches_to_CinC':cross_cinc,
       'n_dedup_flags_global_all_cohorts':len(bad),
       'scheme_note':'Float SPH raw-array hashes are only comparable within SPH, not to T01 digital hashes'}
 return duplicates,bad,stats

def canonical_sph_rows(sphqc,prior_lab):
 lookup={x['record_id']:x for x in prior_lab}
 out=[]
 for qc in sphqc:
  lab=lookup[qc['record_id']]
  v=dict(lab)
  v['dataset']='SPH'
  v['signal_sha256']=qc['sha256_t01_digital']
  v['unreadable']='0' if qc['qc_status']=='OK' and lab.get('error','').startswith('SIGNAL_READ_ERROR_') else lab['unreadable']
  af,afl=int(v['af']),int(v['afl'])
  v['category']=('unreadable' if int(v['unreadable']) else 'both' if af and afl else 'AF_only' if af else 'AFL_only' if afl else 'neither')
  v['fs_hz']=str(qc['fs_hz']);v['duration_s']=str(qc['duration_s']);v['n_leads']=str(qc['n_leads'])
  v['n_samples']=str(qc['n_samples'])
  out.append(v)
 return out

def eligibility_summary(rows,bad):
 allrows=collections.defaultdict(list)
 for x in rows:
  if x['dataset'] in ('SPH','CinC_georgia'):allrows[x['dataset']].append(x)
 res=[];keep={}
 for ds in ('SPH','CinC_georgia'):
  r=allrows[ds]
  eligible=[x for x in r if x['age_group']=='age_ge_18' and (ds,x['record_id']) not in bad]
  keep[ds]={x['record_id'] for x in eligible}
  pids=collections.defaultdict(list)
  for x in eligible:
   if x['patient_id']:pids[x['patient_id']].append(x)
  complete=all(bool(x['patient_id']) for x in eligible)
  if complete:
   n_pat=len(pids);npaf=sum(any(int(q['af']) for q in v) for v in pids.values())
   npafl=sum(any(int(q['afl']) for q in v) for v in pids.values())
   per=npafl//2
  else:n_pat=npaf=npafl=per='NOT_AVAILABLE_NO_COMPLETE_PATIENT_IDS'
  res.append({'dataset':ds,'N_initial_records':len(r),
    'n_excluded_under18':sum(x['age_group']=='age_lt_18' for x in r),
    'n_excluded_missing_age':sum(x['age_group']=='missing' for x in r),
    'n_duplicate_records_flagged':sum((ds,x['record_id']) in bad for x in r),
    'n_eligible_records':len(eligible),'n_eligible_records_AF':sum(int(x['af']) for x in eligible),
    'n_eligible_records_AFL':sum(int(x['afl']) for x in eligible),
    'N_eligible_persons':n_pat,'AF_positive_persons':npaf,'AFL_positive_persons':npafl,
    'expected_AFL_persons_per_50_50_split_floor':per,
    'dedup_rule':'T01 priority; else smallest (dataset, record_id), using T01 digital SHA only for integer SPH, raw-array hash within SPH for float',
    'readable_filter':'NO_QC_BASED_EXCLUSION'})
 return res,keep

def duration_at_native(row):
 try:
  d=float(row['duration_s']);fs=float(row['fs_hz'])
  return fs>0 and math.isfinite(d) and d>=10.0
 except (TypeError,KeyError,ValueError):return False

def durations(sphrows,georgia,keep):
 allrows={'SPH':sphrows,'CinC_georgia':georgia};data=[]
 for ds,rs in allrows.items():
  grouped=collections.defaultdict(list)
  for x in rs:
   ns=str(x.get('n_samples',''))
   grouped[(str(x.get('fs_hz','')),ns,str(x.get('duration_s','')))].append(x)
  for (fs,ns,d),sub in sorted(grouped.items()):
   long=[x for x in sub if duration_at_native(x)]
   el=[x for x in long if x['record_id'] in keep[ds]]
   data.append(dict(dataset=ds,fs_hz=fs,n_samples=ns,duration_s=d,
    n_records=len(sub),n_AF=sum(int(x['af']) for x in sub),n_AFL=sum(int(x['afl']) for x in sub),
    n_native_ge_10s=len(long),n_eligible_ge_10s=len(el),
    n_eligible_ge_10s_AF=sum(int(x['af']) for x in el),
    n_eligible_ge_10s_AFL=sum(int(x['afl']) for x in el)))
 return data

def qc_summary(qc):
 ok=[x for x in qc if x['qc_status']=='OK']
 def ss(key):return sum(int(x[key])>0 for x in ok)
 return [{'dataset':'SPH','N_records':len(qc),'readable':len(ok),'unreadable':len(qc)-len(ok),
     'n_nan_records':ss('any_nan'),'n_flat_lead_records':ss('flat_lead_count_t03'),
     'n_clipping_records':ss('clipping_lead_count_t03'),
     'lead_order_match':sum(x['lead_order_matches_ptb']==1 or x['lead_order_matches_ptb']=='1' for x in ok),
     'lead_order_mismatch':sum(x['lead_order_matches_ptb']==0 or x['lead_order_matches_ptb']=='0' for x in ok),
     'lead_order_not_documented':sum(x['lead_order_matches_ptb']=='NOT_DOCUMENTED' for x in ok),
     'units_documented':sum(x['unit_status']=='DOCUMENTED_IN_HDF5_ATTR' for x in ok),
     'units_not_documented':sum(x['unit_status']=='UNITS_NOT_DOCUMENTED' for x in ok),
     'hash_t01_comparable':sum(bool(x['sha256_t01_digital']) for x in ok),
     'hash_t01_not_comparable':sum(not bool(x['sha256_t01_digital']) for x in ok)}]
