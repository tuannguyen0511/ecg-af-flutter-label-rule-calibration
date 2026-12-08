"""NCHU_5090_A03 T07: sequential approved download, label and duplicate audit.

No models, dataset split, raw PTB/LSAS test read, or MIMIC waveform access.
"""
from __future__ import annotations
import argparse,collections,csv,json,os,sys,time,traceback
from pathlib import Path
from t07_common import (digest,digest_bytes,read_csv,csv_blob,write_immutable,
                        manifest_outputs,verify_frozen,snapshots,append_registry)
from t07_download import (sph_discovery,cinc_discovery,mimic_discovery,download_dataset,
                          get_sums,CINC_BASE,parse_sums,MIMIC_FILES)
from t07_labels import (LABEL_COLS,scan_sph,scan_cinc,scan_mimic)
from t07_analysis import (compute_statistics,duplicate_audit,eligibility)

COLS={
 'cohort_summary.csv':['dataset','N_records','N_patients','patient_id_completeness','AF_only','AFL_only',
       'both','neither','unreadable','AF_code_present','AFL_code_present',
       'sampling_rate_distribution','duration_s_distribution','lead_count_distribution',
       'signal_hash_assessed','machine_label_arm'],
 'metadata_distributions.csv':['dataset','dimension','value','records'],
 'patient_summary.csv':['dataset','patient_id','n_records','any_AF','any_AFL','any_both','n_unreadable'],
 'records_per_patient.csv':['dataset','records_per_patient','n_patients'],
 'batch_site_semantics.csv':['dataset','dimension','group_value','n_records','n_AF','n_AFL',
     'share_AF','share_AFL','flag_AFL_share_over_50pct','flag_AF_zero_AFL_count_over_50'],
 'exact_duplicate_groups.csv':['sha256','group_size','cross_to_T01','dataset','record_id','origin','variant','cross_T07_cohort'],
 'eligibility_counts.csv':['dataset','N_initial_records','n_excluded_under18','n_excluded_missing_age',
    'n_duplicate_records_flagged','n_eligible_records','n_eligible_records_AF','n_eligible_records_AFL',
    'N_eligible_persons','AF_positive_persons','AFL_positive_persons',
    'expected_AFL_persons_per_50_50_split_floor','dedup_rule','readable_filter'],
 'sph_aha_code_rows.csv':['code','description_verbatim','row_full_json'],
 'download_checksums.csv':['group','rel','url','size','sha256','official_sha256','official_md5','verification'],
 'source_licenses.csv':['source','article_id','license_verbatim','license_url','item_page'],
 'source_sizes.csv':['source','group','file_count','official_selected_bytes','source_page_full_dataset_size','free_disk_before_download_bytes'],
 'mimic_unmatched_measurements.csv':['kind','count']}

def jblob(v):return (json.dumps(v,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode('utf-8')

def verify_config(root):
 import yaml
 path=Path(root)/'configs/t07_cohorts.yaml'
 with path.open('r',encoding='utf-8') as f:c=yaml.safe_load(f)
 if c.get('project_id')!='NCHU_5090_A03' or c.get('task_id')!='T07':raise RuntimeError('T07_CONFIG_PROJECT_MISMATCH')
 if c.get('SPH',{}).get('af_primary_statement')!='50' or c.get('SPH',{}).get('afl_primary_statement')!='51':raise RuntimeError('T07_CONFIG_SPH_LABEL_CHANGE')
 if c.get('CinC2021',{}).get('af_snomed')!='164889003' or c.get('CinC2021',{}).get('afl_snomed')!='164890007':raise RuntimeError('T07_CONFIG_CINC_LABEL_CHANGE')
 if c.get('source_sequence')!=['SPH','CinC2021','MIMIC_IV_ECG']:raise RuntimeError('T07_CONFIG_SOURCE_SEQUENCE_CHANGE')
 if not c.get('MIMIC_IV_ECG',{}).get('no_waveform_hashing'):raise RuntimeError('T07_CONFIG_MIMIC_SCOPE_CHANGE')
 print('T07_CONFIG_HASH='+digest(path),flush=True)

def assess_environment():
 for module in ('numpy','scipy','h5py'):
  try:
   m=__import__(module)
  except ImportError as e:
   raise RuntimeError('T07_ENVIRONMENT_MISSING_MODULE '+module+'; do not install without Director approval') from e
  print('T07_ENV_MODULE='+module+' '+str(getattr(m,'__version__','present')),flush=True)

def dataset_registry_record(ds,items,discover):
 url=discover['source_url']; lic='; '.join(x['license_verbatim'] for x in discover['licenses'])
 h=digest_bytes(jblob(sorted((x['rel'],x['sha256']) for x in items)))
 return {'registry_id':ds,'source':ds,'version':'v1' if ds=='SPH' else 'v1.0.3' if ds.startswith('CinC') else 'v1.0',
     'url':url,'storage':items[0]['rel'].split('/')[0] if items else '',
     'evidence_sha256':h,'license':lic}

def verify_mimic_official(raw,items):
 origin=Path(raw)/'MIMIC_IV_ECG_v1.0/SHA256SUMS.txt'
 expected={}
 selected={x['name'] for x in items}-{'SHA256SUMS.txt'}
 with origin.open('rt',encoding='utf-8',errors='replace') as f:
  for line in f:
   parts=line.strip().split(maxsplit=1)
   if len(parts)!=2:continue
   code,path=parts
   if not __import__('re').fullmatch(r'[0-9a-fA-F]{64}',code):continue
   path=path.lstrip('*').lstrip('./')
   if path in selected:
    if path in expected:raise RuntimeError('T07_MIMIC_OFFICIAL_HASH_DUPLICATED '+path)
    expected[path]=code.lower()
 for x in items:
  if x['name'] in expected and x['sha256']!=expected[x['name']]:
   raise RuntimeError('T07_MIMIC_OFFICIAL_SHA256_MISMATCH '+x['name'])
  x['official_sha256']=expected.get(x['name'],'')
 print('T07_MIMIC_OFFICIAL_SHA256_VERIFIED='+str(len(expected)),flush=True)
 return len(expected)

def create_blobs(rows,sphcodes,all_downloads,discoveries,free_space_before,unmatched,root):
 sums,dist,patients,patient_hist,bygroup=compute_statistics(rows)
 t01_hashes=list(read_csv(Path(root)/'outputs/T01/raw_signal_sha256.csv'))
 duplicate_rows, matched,within,duplicate_stats=duplicate_audit(rows,t01_hashes)
 eligibility_rows=eligibility(rows,matched,within)
 blobs={}
 by=collections.defaultdict(list)
 for x in rows:by[x['dataset']].append(x)
 for ds,records in sorted(by.items()):
  k='labels_'+ds.casefold()+'.csv'
  blobs[k]=csv_blob(LABEL_COLS,sorted(records,key=lambda x:x['record_id']))
 for name,data in [('cohort_summary.csv',sums),('metadata_distributions.csv',dist),
       ('patient_summary.csv',patients),('records_per_patient.csv',patient_hist),
       ('batch_site_semantics.csv',bygroup),('exact_duplicate_groups.csv',duplicate_rows),
       ('eligibility_counts.csv',eligibility_rows),('sph_aha_code_rows.csv',sphcodes),
       ('mimic_unmatched_measurements.csv',[{'kind':'machine_measurement_no_matching_record','count':unmatched}])]:
  blobs[name]=csv_blob(COLS[name],data)
 checks=[]
 for d in all_downloads:
  checks.append({'group':d['group'],'rel':d['rel'],'url':d['url'],'size':d['size_bytes'],
      'sha256':d['sha256'],'official_sha256':d.get('official_sha256') or d.get('sha256','') if d.get('source_sha_is_official',False) else d.get('official_sha256',''),
      'official_md5':d.get('md5',''),
      'verification':'OFFICIAL_SHA256' if (d.get('source_sha_is_official') or d.get('official_sha256')) else 'OFFICIAL_MD5' if d.get('md5') else 'COMPUTED_SHA256_ONLY'})
 blobs['download_checksums.csv']=csv_blob(COLS['download_checksums.csv'],sorted(checks,key=lambda x:x['rel']))
 license_rows=[];size_rows=[]
 for key,obj in discoveries.items():
  for lc in obj['licenses']:
   license_rows.append(dict(source=key,article_id=lc.get('article_id',''),license_verbatim=lc['license_verbatim'],
      license_url=lc.get('license_url',''),item_page=lc['item_page']))
  for group in sorted(set(f['group'] for f in obj['files'])):
   selected=[f for f in obj['files'] if f['group']==group]
   size_rows.append({'source':key,'group':group,'file_count':len(selected),
       'official_selected_bytes':sum(x['size'] for x in selected),
       'source_page_full_dataset_size':obj.get('official_project_total_uncompressed',''),
       'free_disk_before_download_bytes':free_space_before.get(key,'')})
 blobs['source_licenses.csv']=csv_blob(COLS['source_licenses.csv'],sorted(license_rows,key=lambda x:(x['source'],str(x['article_id']))))
 blobs['source_sizes.csv']=csv_blob(COLS['source_sizes.csv'],sorted(size_rows,key=lambda x:(x['source'],x['group'])))
 blobs['source_discovery.json']=jblob(discoveries)
 blobs['duplicate_audit_scope.json']=jblob(duplicate_stats)
 return blobs,sums,duplicate_stats

def report_blob(summaries,duplicate_stats,source_manifest,discovery,blob_names):
 lines=['# NCHU_5090_A03-T07 | Neutral technical report','',
   'STATUS: TASK_PASS only after Windows manifest and rerun gates.','',
   '## Data sources and measured sizes','']
 for k,d in sorted(discovery.items()):
  lines.append('- '+k+': '+str(len(d['files']))+' files; download bytes '+str(sum(x['size'] for x in d['files']))+
         '; full source size '+str(d.get('official_project_total_uncompressed','NOT_REPORTED'))+'; URL '+d['source_url'])
  for l in d['licenses']:lines.append('  - License (verbatim item field): '+l['license_verbatim']+'; source '+l['item_page'])
 lines.extend(['','## Label counts','',
   '| Cohort | N | N patients | AF_only | AFL_only | Both | Neither | Unreadable |',
   '|---|---:|---:|---:|---:|---:|---:|---:|'])
 for r in summaries:
  lines.append('| '+' | '.join(str(r[x]) for x in ('dataset','N_records','N_patients','AF_only','AFL_only','both','neither','unreadable'))+' |')
 lines.extend(['','## Duplicate and overlap scope','',
   '- Reference comparator: existing T01 raw signal hashes, not test waveform reads.',
   '- New SPH/CinC raw digital signals use the exact T01 hash convention.',
   '- MIMIC waveform hashes: NOT_ASSESSABLE_METADATA_ONLY.',
   '- Duplicate statistics: '+json.dumps(duplicate_stats,sort_keys=True),
   '','## Eligibility','',
   '- Age unknown excludes a record for eligibility only; original cohort counts retained.',
   '- Patient counts are NOT_AVAILABLE when source lacks a complete patient ID.',
   '- No models, threshold setting, splitting or LSAS/PTB test waveform access.','',
   '## Frozen inputs','',
   '- Verified manifests and model hashes: '+json.dumps(source_manifest,sort_keys=True),
   '','## Deliverables checklist',''])
 for n in sorted(blob_names):lines.append('- [x] `outputs/T07/'+n+'`')
 lines.extend(['- [x] `outputs/T07/MANIFEST.sha256`',
     '- [x] `reports/NCHU_5090_A03-T07_REPORT.md`',
     '- [x] `configs/t07_cohorts.yaml`',
     '- [x] `src/t07_common.py`, `src/t07_download.py`, `src/t07_labels.py`, `src/t07_analysis.py`, `src/t07_run.py`',
     '- [x] `tests/test_t07_labels.py`, `tests/test_t07_synthetic.py`',
     '- [x] `logs/NCHU_5090_A03-T07_<timestamp>.log`','',
     '## Caveats recorded, not resolved','',
     '- MIMIC labels are machine-generated and metadata-only, as ordered.',
     '- For cohorts without patient IDs, person-level eligibility is not reported.',
     '- MD5 or source SHA checks are used where supplied; otherwise computed SHA-256 is recorded.'])
 return ('\n'.join(lines)+'\n').encode('utf-8')

def run(root,verify_only=False):
 root=Path(root).resolve();raw=root.parent/'Shared_Data/raw';shared=raw.parent
 print('PROJECT_ID=NCHU_5090_A03 TASK_ID=T07 MODE='+('FRESH_RESCAN' if verify_only else 'RUN'),flush=True)
 source_manifest=verify_frozen(root)
 verify_config(root)
 before=snapshots(root)
 if not raw.is_dir():raise RuntimeError('T07_SHARED_RAW_ROOT_NOT_FOUND')
 if not (shared/'DATA_SOURCE_REGISTRY.md').is_file():raise RuntimeError('T07_SOURCE_REGISTRY_MISSING')
 assess_environment()
 out=root/'outputs/T07'
 existing=out/'source_discovery.json'
 if verify_only:
  if not existing.is_file():raise RuntimeError('T07_FRESH_SOURCE_DISCOVERY_NOT_FOUND')
  discoveries=json.loads(existing.read_text('utf-8'))
  print('T07_FRESH_SOURCE_DISCOVERY_REUSED=YES',flush=True)
 else:
  if existing.exists():
   discoveries=json.loads(existing.read_text('utf-8'))
   print('T07_SOURCE_DISCOVERY_REUSED=YES',flush=True)
  else:
   print('RUN=T07 official source-size discovery BEFORE any dataset payload downloads',flush=True)
   sph=sph_discovery()
   mimic=mimic_discovery()
   # D2 official full uncompressed size from PhysioNet source page.
   print('T07_OFFICIAL_TOTAL_SIZE_D1_BYTES='+str(sum(x['size'] for x in sph['files'])),flush=True)
   print('T07_OFFICIAL_TOTAL_SIZE_D2_FULL_SOURCE=12.6_GB (selected folders size checked prior to their download)',flush=True)
   print('T07_OFFICIAL_TOTAL_SIZE_D3_METADATA_BYTES='+str(sum(x['size'] for x in mimic['files'])),flush=True)
   print('T07_FREE_DISK_BYTES='+str(__import__('shutil').disk_usage(raw).free),flush=True)
   discoveries={'SPH':sph,'MIMIC_IV_ECG':mimic}
  # D2 source SHA256SUMS is public metadata and is downloaded only when entering D2 phase.
 if verify_only and 'CinC2021' not in discoveries:raise RuntimeError('T07_CINC_DISCOVERY_MISSING_ON_RERUN')
 all_downloads=[];all_rows=[];registry=[];free_space={};sphcodes=[];mimic_unmatched=0
 # Dataset D1. Never continue if any step fails.
 free_space['SPH']=__import__('shutil').disk_usage(raw).free
 d1=download_dataset('SPH',raw,discoveries['SPH']) if not verify_only else rescan_existing(raw,discoveries['SPH'])
 all_downloads.extend(d1)
 sphrows,sphcodes=scan_sph(raw,discoveries['SPH']['files'])
 all_rows.extend(sphrows)
 registry.append(dataset_registry_record('SPH',d1,discoveries['SPH']))
 if not verify_only:append_registry(shared,registry[-1:])
 print('T07_D1_COMPLETE_SHA256_AND_LABEL_PASS',flush=True)
 # Dataset D2. Discover exact target size using official checksums and curl HEAD before payload download.
 if 'CinC2021' not in discoveries:
  sums=get_sums(CINC_BASE,raw/'CinC2021_v1.0.3','SHA256SUMS.txt')
  discoveries['CinC2021']=cinc_discovery(sums,cache_path=root/'logs/T07_D2_HEAD_SIZES_v1.sqlite3',raw=raw)
  print('T07_OFFICIAL_D2_SELECTED_SIZE_BYTES='+str(sum(x['size'] for x in discoveries['CinC2021']['files'])),flush=True)
 free_space['CinC2021']=__import__('shutil').disk_usage(raw).free
 d2=download_dataset('CinC2021',raw,discoveries['CinC2021']) if not verify_only else rescan_existing(raw,discoveries['CinC2021'])
 for item in d2:item['source_sha_is_official']=True
 all_downloads.extend(d2)
 cincrows=scan_cinc(raw,discoveries['CinC2021']['files'])
 all_rows.extend(cincrows)
 for arm in ('georgia','cpsc_2018','cpsc_2018_extra'):
  one=[x for x in d2 if x['group']==arm]
  registry.append(dataset_registry_record('CinC2021_'+arm,one,discoveries['CinC2021']))
 if not verify_only:append_registry(shared,registry[-3:])
 print('T07_D2_COMPLETE_SHA256_AND_LABEL_PASS',flush=True)
 # Dataset D3: only five approved root metadata/label files. No waveform directories.
 free_space['MIMIC_IV_ECG']=__import__('shutil').disk_usage(raw).free
 d3=download_dataset('MIMIC_IV_ECG',raw,discoveries['MIMIC_IV_ECG']) if not verify_only else rescan_existing(raw,discoveries['MIMIC_IV_ECG'])
 verify_mimic_official(raw,d3)
 all_downloads.extend(d3)
 mimicrows,mimic_unmatched=scan_mimic(raw,discoveries['MIMIC_IV_ECG']['files'])
 all_rows.extend(mimicrows)
 registry.append(dataset_registry_record('MIMIC_IV_ECG',d3,discoveries['MIMIC_IV_ECG']))
 if not verify_only:append_registry(shared,registry[-1:])
 print('T07_D3_METADATA_ONLY_PASS WAVEFORM_FILES_DOWNLOADED=0',flush=True)
 blobs,summaries,duplicate_stats=create_blobs(all_rows,sphcodes,all_downloads,discoveries,free_space,mimic_unmatched,root)
 # Volatile free space cannot enter a deterministic manifest. Remove from persisted CSV.
 from io import StringIO
 size_rows=list(csv.DictReader(StringIO(blobs['source_sizes.csv'].decode('utf-8'))))
 for row in size_rows:row['free_disk_before_download_bytes']='SEE_EXECUTION_LOG'
 blobs['source_sizes.csv']=csv_blob(COLS['source_sizes.csv'],size_rows)
 # For reruns the source manifests are authoritative and fixed. No dynamic timestamps in blobs.
 manifest_outputs(out,blobs,verify_only=verify_only)
 report=report_blob(summaries,duplicate_stats,source_manifest,discoveries,blobs)
 if verify_only and not (root/'reports/NCHU_5090_A03-T07_REPORT.md').is_file():
  raise RuntimeError('T07_REPORT_MISSING_ON_FRESH_RUN')
 write_immutable(root/'reports/NCHU_5090_A03-T07_REPORT.md',report)
 print('T07_REPORT_SHA256='+digest(root/'reports/NCHU_5090_A03-T07_REPORT.md'),flush=True)
 if snapshots(root)!=before:raise RuntimeError('T07_FROZEN_CODE_CONFIG_PLAN_CHANGED')
 if verify_frozen(root)!=source_manifest:
  raise RuntimeError('T07_FROZEN_INPUT_RECEIPT_CHANGED')
 print('T07_FROZEN_UNCHANGED=YES',flush=True)
 if verify_only:print('T07_FRESH_DETERMINISM_PASS',flush=True)
 else:print('T07_DOWNLOAD_AND_AUDIT_PASS',flush=True)
 return 0

def rescan_existing(raw,discover):
 from t07_download import download_one
 result=[]
 for x in discover['files']:
  # The file MUST already exist. No network calls permitted on rerun.
  fp=Path(raw)/x['rel']
  if not fp.is_file():raise RuntimeError('T07_FRESH_SOURCE_FILE_MISSING '+str(fp))
  outcome=download_one(x,fp)
  result.append(dict(x,**outcome))
 return result

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--project-root',required=True)
 parser.add_argument('--fresh',action='store_true')
 a=parser.parse_args()
 try:sys.exit(run(a.project_root,a.fresh))
 except Exception as e:
  print('T07_TASK_FAIL='+type(e).__name__+': '+str(e),flush=True)
  traceback.print_exc();sys.exit(2)
