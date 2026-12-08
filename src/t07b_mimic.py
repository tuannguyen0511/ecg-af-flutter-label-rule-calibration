"""Metadata-only earliest-ECG-per-subject selection; no waveform opening or network."""
from __future__ import annotations
import collections, datetime as dt, re, sqlite3, tempfile
from pathlib import Path
from t07b_common import csv_rows

SELECT_COLS=['subject_id','selected_study_id','selected_ecg_time','selection_status',
 'n_subject_records','n_records_missing_ecg_time','category','af','afl','machine_label_unreadable',
 'waveform_path','sha256sums_hea_listed','sha256sums_dat_listed',
 'waveform_bytes','waveform_byte_status']
SUM_COLS=['cohort','N_subjects','AF_only','AFL_only','both','neither','unreadable',
 'N_selection_complete','N_selection_incomplete_ecg_time','N_subjects_all_times_missing',
 'N_selected_hea_hashes_present','N_selected_dat_hashes_present',
 'selected_waveform_total_bytes','selected_waveform_total_bytes_status','label_source']

def normalized_time(s):
 s=str(s or '').strip()
 if not s:return ''
 try:
  t=dt.datetime.fromisoformat(s.replace('Z','+00:00'))
  if t.tzinfo is not None:t=t.astimezone(dt.timezone.utc).replace(tzinfo=None)
  return t.isoformat(timespec='microseconds')
 except ValueError:return ''

def check_waveform_base(v):
 x=str(v).strip().replace('\\','/')
 if not re.fullmatch(r'files/p\d{4}/p\d+/s\d+/\d+',x):
  raise ValueError('MIMIC_UNEXPECTED_WAVEFORM_PATH '+x[:180])
 return x

def run_selection(root,raw,source_files):
 base={f['name']:Path(raw)/f['rel'] for f in source_files}
 for name in ('machine_measurements.csv','record_list.csv','SHA256SUMS.txt'):
  if name not in base or not base[name].is_file():raise RuntimeError('T07B_MIMIC_REQUIRED_METADATA_MISSING '+name)
 with tempfile.TemporaryDirectory(prefix='T07B_MIMIC_SQL_',dir=Path(root)/'logs') as tmp:
  conn=sqlite3.connect(str(Path(tmp)/'mimic_index.sqlite'))
  try:
   conn.execute('CREATE TABLE rec (study TEXT PRIMARY KEY, subject TEXT NOT NULL, path TEXT NOT NULL, ecg_time TEXT NOT NULL DEFAULT "", raw_time TEXT NOT NULL DEFAULT "", machine_pid TEXT NOT NULL DEFAULT "")')
   batch=[];n=0
   for r in csv_rows(base['record_list.csv']):
    study=str(r.get('study_id','')).strip();pid=str(r.get('subject_id','')).strip()
    if not re.fullmatch(r'\d+',study) or not re.fullmatch(r'\d+',pid):raise RuntimeError('T07B_MIMIC_ID_INVALID')
    path=check_waveform_base(r.get('path',''))
    ts=str(r.get('ecg_time','')).strip()
    batch.append((study,pid,path,normalized_time(ts),ts,''));n+=1
    if len(batch)==8000:
     try:conn.executemany('INSERT INTO rec VALUES (?,?,?,?,?,?)',batch)
     except sqlite3.IntegrityError as exc:raise RuntimeError('T07B_MIMIC_DUPLICATE_STUDY') from exc
     conn.commit();batch=[]
    if n%200000==0:print(f'T07B_MIMIC_RECORD_INDEX_PROGRESS={n}',flush=True)
   if batch:conn.executemany('INSERT INTO rec VALUES (?,?,?,?,?,?)',batch);conn.commit()
   m=0;updates=[]
   for r in csv_rows(base['machine_measurements.csv']):
    study=str(r.get('study_id','')).strip()
    if not re.fullmatch(r'\d+',study):raise RuntimeError('T07B_MIMIC_MACHINE_ID_INVALID')
    ts=str(r.get('ecg_time','')).strip()
    updates.append((normalized_time(ts),ts,str(r.get('subject_id','')).strip(),study));m+=1
    if len(updates)==8000:
     conn.executemany('''UPDATE rec SET ecg_time=CASE WHEN ? != '' THEN ? ELSE ecg_time END,
      raw_time=CASE WHEN ? != '' THEN ? ELSE raw_time END, machine_pid=? WHERE study=?''',
       [(z,z,rawtm,rawtm,pid,studyid) for z,rawtm,pid,studyid in updates]);conn.commit();updates=[]
    if m%200000==0:print(f'T07B_MIMIC_MACHINE_TIME_PROGRESS={m}',flush=True)
   if updates:conn.executemany('''UPDATE rec SET ecg_time=CASE WHEN ? != '' THEN ? ELSE ecg_time END,
      raw_time=CASE WHEN ? != '' THEN ? ELSE raw_time END, machine_pid=? WHERE study=?''',
       [(z,z,rawtm,rawtm,pid,studyid) for z,rawtm,pid,studyid in updates]);conn.commit()
   conflicts=conn.execute("SELECT count(*) FROM rec WHERE machine_pid != '' AND machine_pid != subject").fetchone()[0]
   if conflicts:raise RuntimeError('T07B_MIMIC_MACHINE_SUBJECT_CONFLICT count='+str(conflicts))
   conn.execute('CREATE INDEX idx_rec_subject ON rec (subject,ecg_time,study)')
   selected={}
   sql='''SELECT subject,study,path,ecg_time,n_total,n_missing FROM (
      SELECT subject,study,path,ecg_time,
        COUNT(*) OVER (PARTITION BY subject) AS n_total,
        SUM(CASE WHEN ecg_time='' THEN 1 ELSE 0 END) OVER (PARTITION BY subject) AS n_missing,
        ROW_NUMBER() OVER (PARTITION BY subject ORDER BY CASE WHEN ecg_time='' THEN 1 ELSE 0 END,
           ecg_time, CAST(study AS INTEGER)) AS rank
      FROM rec ) WHERE rank=1 ORDER BY CAST(subject AS INTEGER)'''
   for pid,study,path,ts,n_total,n_missing in conn.execute(sql):
    selected[str(study)]={'subject_id':str(pid),'selected_study_id':str(study),
        'selected_ecg_time':ts if ts else 'NOT_AVAILABLE',
        'selection_status':'COMPLETE_EARLIEST_ECG_TIME' if n_missing==0 else
           'ALL_TIMES_MISSING_STUDY_ID_FALLBACK' if n_missing==n_total else
           'INCOMPLETE_TIMELINE_EARLIEST_KNOWN_ONLY',
        'n_subject_records':n_total,'n_records_missing_ecg_time':n_missing,
        'waveform_path':path}
   print(f'T07B_MIMIC_SELECTION_INDEX_PASS studies={n} subjects={len(selected)}',flush=True)
  finally:conn.close()
 # Exact T07 machine labels, no reinterpretation. Match only selected study IDs.
 for r in csv_rows(Path(root)/'outputs/T07/labels_mimic_iv_ecg.csv'):
  key=r['record_id'];v=selected.get(key)
  if v is None:continue
  if r['patient_id'] and r['patient_id']!=v['subject_id']:
   raise RuntimeError('T07B_MIMIC_T07_LABEL_PATIENT_CONFLICT '+key)
  v.update(category=r['category'],af=int(r['af']),afl=int(r['afl']),
          machine_label_unreadable=int(r['unreadable']))
 if any('category' not in x for x in selected.values()):
  raise RuntimeError('T07B_MIMIC_SELECTED_LABEL_NOT_FOUND')
 # SHA256SUMS supplies SHA hashes, NOT byte lengths. Inspect only listing lines.
 expected={v['waveform_path']+ext:(key,ext) for key,v in selected.items() for ext in ('.hea','.dat')}
 found=set()
 with base['SHA256SUMS.txt'].open('rt',encoding='utf-8',errors='replace') as f:
  for line in f:
   a=line.strip().split(maxsplit=1)
   if len(a)!=2 or not re.fullmatch(r'[0-9a-fA-F]{64}',a[0]):continue
   name=a[1].strip().lstrip('*')
   while name.startswith('./'):name=name[2:]
   if name in expected:found.add(name)
 out=[]
 for row in selected.values():
  b=row['waveform_path']
  row['sha256sums_hea_listed']=int((b+'.hea') in found)
  row['sha256sums_dat_listed']=int((b+'.dat') in found)
  row['waveform_bytes']='NOT_AVAILABLE'
  row['waveform_byte_status']='NOT_AVAILABLE_NO_LOCAL_SIZE_LISTING_NO_WAVEFORMS'
  out.append(row)
 out.sort(key=lambda v:int(v['subject_id']))
 categories=collections.Counter(x['category'] for x in out)
 if sum(categories.values())!=len(out):raise RuntimeError('T07B_MIMIC_CATEGORY_COUNT_MISMATCH')
 summary=[{'cohort':'MIMIC_IV_ECG_MACHINE_LABEL','N_subjects':len(out),
     'AF_only':categories['AF_only'],'AFL_only':categories['AFL_only'],
     'both':categories['both'],'neither':categories['neither'],'unreadable':categories['unreadable'],
     'N_selection_complete':sum(x['selection_status']=='COMPLETE_EARLIEST_ECG_TIME' for x in out),
     'N_selection_incomplete_ecg_time':sum(x['selection_status']!='COMPLETE_EARLIEST_ECG_TIME' for x in out),
     'N_subjects_all_times_missing':sum(x['selection_status']=='ALL_TIMES_MISSING_STUDY_ID_FALLBACK' for x in out),
     'N_selected_hea_hashes_present':sum(int(x['sha256sums_hea_listed']) for x in out),
     'N_selected_dat_hashes_present':sum(int(x['sha256sums_dat_listed']) for x in out),
     'selected_waveform_total_bytes':'NOT_AVAILABLE',
     'selected_waveform_total_bytes_status':'SHA256SUMS_HAS_HASHES_NO_FILE_LENGTHS;NO_NETWORK_OR_WAVEFORMS_PERMITTED',
     'label_source':'MACHINE_LABEL'}]
 print('T07B_MIMIC_SUBJECT_COUNTS_SUM_TO_N=PASS N='+str(len(out)),flush=True)
 return out,summary
