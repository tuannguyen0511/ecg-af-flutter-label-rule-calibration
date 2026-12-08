"""Locked T07 code-only label rules and cohort extraction. No model / old test reads."""
from __future__ import annotations
import collections,csv,json,os,re,stat,tarfile
from pathlib import Path
from t07_common import raw_signal_digest,read_csv

AF_CODE='164889003'; AFL_CODE='164890007'
AH_AF='50'; AH_AFL='51'
RX_AF=re.compile(r'\batrial fibrillation\b',re.I)
RX_AFL=re.compile(r'\batrial flutter\b',re.I)
RX_MIXED=re.compile(r'\bfib(rillation)?[- /]?flutter\b',re.I)
RX_TOK_AF=re.compile(r'\bAF\b',re.I)
RX_TOK_AFL=re.compile(r'\bAFL\b',re.I)
LABEL_COLS=('dataset','record_id','patient_id','category','af','afl','unreadable','ambiguous','ambiguity_mixed','ambiguity_af_token','ambiguity_afl_token','age','age_group','sex','fs_hz','duration_s','n_leads','source_folder','id_block_1000','site','acquisition_year','signal_sha256','signal_hash_status','label_source','error')

def category(af,afl,unreadable=False):
 return 'unreadable' if unreadable else 'both' if af and afl else 'AF_only' if af else 'AFL_only' if afl else 'neither'

def age_group(x):
 if x is None or str(x).strip().lower() in ('','nan','none','unknown','n/a'):
  return 'missing'
 try:
  value=float(str(x).strip())
  if not (value>=0 and value<125):return 'missing'
  return 'age_ge_18' if value>=18 else 'age_lt_18'
 except (ValueError,OverflowError):return 'missing'

def sex_normalize(x):
 val=str(x or '').strip().casefold()
 return 'Male' if val in ('m','male','1','man') else 'Female' if val in ('f','female','0','woman') else 'missing' if val in ('','nan','unknown','none') else 'other_or_unreported'

def aha_codes(cell):
 if cell is None or not str(cell).strip():return [],False
 parts=[x.strip() for x in str(cell).split(';') if x.strip()]
 if not parts:return [],False
 codes=[]
 for item in parts:
  if not re.fullmatch(r'\d+(?:\+\d+)*',item):return [],False
  codes.append(item.split('+')[0])
 return codes,True

def dx_codes(cell):
 if cell is None or not str(cell).strip():return [],False
 parts=[x.strip() for x in re.split(r'[,;]',str(cell)) if x.strip()]
 if not parts or any(not x.isdecimal() for x in parts):return [],False
 return parts,True

def label_sph(cell):
 codes,ok=aha_codes(cell)
 return AH_AF in codes,AH_AFL in codes,ok

def label_cinc(cell):
 codes,ok=dx_codes(cell)
 return AF_CODE in codes,AFL_CODE in codes,ok

def label_mimic(lines):
 texts=[str(t).strip() for t in lines if t is not None and str(t).strip() and str(t).lower()!='nan']
 raw=' | '.join(texts)
 af=bool(RX_AF.search(raw));afl=bool(RX_AFL.search(raw))
 mixed=bool(RX_MIXED.search(raw));tok_af=bool(RX_TOK_AF.search(raw));tok_afl=bool(RX_TOK_AFL.search(raw))
 return {'af':af,'afl':afl,'valid':bool(raw),'ambiguous':int(mixed or tok_af or tok_afl),
         'ambiguity_mixed':int(mixed),'ambiguity_af_token':int(tok_af),'ambiguity_afl_token':int(tok_afl)}

def id_block(idtext):
 m=re.search(r'(\d+)(?!.*\d)',str(idtext))
 return str((int(m.group(1))-1)//1000+1).zfill(4) if m else 'UNKNOWN'

def base_row(ds,rid,pid,af,afl,valid,age='',sex='',fs='',duration='',leads='',source='',sha='',hashstat='',site='',year='',error='',ambiguity=None):
 amb=ambiguity or {}
 read=not valid
 return dict(dataset=ds,record_id=str(rid),patient_id=str(pid or ''),category=category(af,afl,read),
    af=int(bool(af)),afl=int(bool(afl)),unreadable=int(read),ambiguous=amb.get('ambiguous',0),
    ambiguity_mixed=amb.get('ambiguity_mixed',0),ambiguity_af_token=amb.get('ambiguity_af_token',0),
    ambiguity_afl_token=amb.get('ambiguity_afl_token',0),age=str(age or ''),age_group=age_group(age),
    sex=sex_normalize(sex),fs_hz=str(fs),duration_s=str(duration),n_leads=str(leads),
    source_folder=source,id_block_1000=id_block(rid),site=str(site),acquisition_year=str(year),
    signal_sha256=sha,signal_hash_status=hashstat,label_source='MACHINE_LABEL' if ds=='MIMIC_IV_ECG' else 'SOURCE_CODE',error=error)

def check_sph_dictionary(path):
 entries=list(read_csv(path))
 if not entries:raise RuntimeError('T07_SPH_CODE_DICTIONARY_EMPTY')
 cols=entries[0].keys()
 code_col=next((k for k in cols if k.casefold()=='code'),None)
 desc_col=next((k for k in cols if k.casefold()=='description'),None)
 if not code_col or not desc_col:raise RuntimeError('T07_SPH_DICTIONARY_COLUMNS_NOT_FOUND')
 matched=[]
 for code,target in [('50','fibrillation'),('51','flutter')]:
  rows=[x for x in entries if str(x[code_col]).strip()==code]
  if len(rows)!=1 or not ('atrial' in rows[0][desc_col].lower() and target in rows[0][desc_col].lower()):
   raise RuntimeError('T07_SPH_AHA_CODE_NOT_CONFIRMED code='+code+' rows='+repr(rows[:2]))
  matched.append({'code':code,'description_verbatim':rows[0][desc_col],'row_full_json':json.dumps(rows[0],sort_keys=True,ensure_ascii=False)})
 print('T07_SPH_AHA_DICTIONARY_VERIFIED='+json.dumps(matched,ensure_ascii=False),flush=True)
 return matched

def extract_sph_tar(archive,dest):
 """Extract only regular Axxxxx.h5 members; reject links, devices, duplicate names/traversals."""
 dest=Path(dest)
 dest.mkdir(parents=True,exist_ok=True)
 found=set()
 with tarfile.open(archive,'r:*') as tar:
  for entry in tar:
   if entry.isdir():continue
   if not entry.isfile():raise RuntimeError('T07_SPH_TAR_UNSAFE_MEMBER '+entry.name)
   norm=entry.name.replace('\\','/')
   parts=norm.split('/')
   if norm.startswith('/') or any(x in ('..','') for x in parts):raise RuntimeError('T07_SPH_TAR_TRAVERSAL '+norm)
   leaf=parts[-1]
   if not re.fullmatch(r'A\d{5}\.h5',leaf):raise RuntimeError('T07_SPH_UNEXPECTED_TAR_MEMBER '+norm)
   if leaf in found:raise RuntimeError('T07_SPH_DUPLICATE_ARCHIVE_MEMBER '+leaf)
   found.add(leaf)
   p=dest/leaf
   if p.is_symlink():raise RuntimeError('T07_SPH_SYMLINK_EXTRACT_TARGET')
   if p.exists():
    if p.stat().st_size!=entry.size:raise RuntimeError('T07_SPH_PREEXISTING_EXTRACT_SIZE_MISMATCH '+leaf)
    os.chmod(p,stat.S_IREAD)
    continue
   payload=tar.extractfile(entry)
   if payload is None:raise RuntimeError('T07_SPH_ARCHIVE_READ_ERROR '+leaf)
   with p.open('xb') as dst:
    remaining=entry.size
    while remaining:
     chunk=payload.read(min(4*1024*1024,remaining))
     if not chunk:raise RuntimeError('T07_SPH_TAR_TRUNCATED '+leaf)
     dst.write(chunk);remaining-=len(chunk)
   # Extracted raw ECGs are read-only once their archive has been verified.
   os.chmod(p,stat.S_IREAD)
 if not found:raise RuntimeError('T07_SPH_ARCHIVE_EMPTY')
 print('T07_SPH_EXTRACTION_PASS records='+str(len(found)),flush=True)
 return found

def year_from_metadata(row):
 for k in ('Year','Acquisition_Year','Acquisition_Date','AcquisitionDate','Acquisition_date','Recording_Date','ECG_Date','Date'):
  val=str(row.get(k,'')).strip()
  m=re.search(r'\b(?:19|20)\d{2}\b',val)
  if m:return m.group(0)
 return ''

def scan_sph(raw,files):
 import h5py,numpy as np
 byname={}
 for item in files:
  name=item['name']
  if name in byname:raise RuntimeError('T07_SPH_DUPLICATE_OFFICIAL_FILENAME '+name)
  byname[name]=Path(raw)/item['rel']
 if not {'code.csv','metadata.csv'}<=set(byname) or not ({'records.tar','records.tar.gz'} & set(byname)):
  raise RuntimeError('T07_SPH_REQUIRED_FILES_IN_DOWNLOAD')
 dictrows=check_sph_dictionary(byname['code.csv'])
 dest=Path(raw)/'SPH_figshare_5779802_v1/extracted_records'
 archive=byname.get('records.tar') or byname.get('records.tar.gz')
 found=extract_sph_tar(archive,dest)
 seen=set();results=[]
 for i,row in enumerate(read_csv(byname['metadata.csv']),1):
  rid=str(row.get('ECG_ID','')).strip()
  if not re.fullmatch(r'A\d{5}',rid) or rid in seen:raise RuntimeError('T07_SPH_INVALID_OR_DUPLICATE_ECG_ID '+rid)
  seen.add(rid)
  af,afl,ok=label_sph(row.get('AHA_Code',''))
  p=dest/(rid+'.h5');hashstat='NOT_AVAILABLE';signal_hash='';nleads='';duration='';err=''
  if not p.is_file():err='MISSING_SIGNAL';ok=False
  else:
   try:
    with h5py.File(p,'r') as f:
     if 'ecg' not in f:raise ValueError('MISSING_ECG_DATASET')
     x=np.asarray(f['ecg'])
    if x.ndim!=2 or x.shape[0]!=12 or not np.issubdtype(x.dtype,np.integer):
     raise ValueError('BAD_ECG_SHAPE_OR_NONINTEGER')
    nleads='12';duration=format(x.shape[1]/500,'.5f')
    signal_hash=raw_signal_digest(x.T);hashstat='CANONICAL_T01_DIGITAL_SHA256'
   except Exception as e:err='SIGNAL_READ_ERROR_'+type(e).__name__;ok=False
  r=base_row('SPH',rid,row.get('Patient_ID'),af,afl,ok,row.get('Age',''),row.get('Sex','') or row.get('Gender',''),
       500,duration,nleads,'SPH',signal_hash,hashstat,
       site=row.get('Site',''),year=year_from_metadata(row),error=err)
  results.append(r)
  if i%3000==0:print('T07_SPH_LABEL_PROGRESS='+str(i),flush=True)
 if found!={r['record_id']+'.h5' for r in results if (dest/(r['record_id']+'.h5')).exists()}:
  raise RuntimeError('T07_SPH_ARCHIVE_METADATA_RECORD_SET_MISMATCH')
 print('T07_SPH_LABEL_SCAN_PASS records='+str(len(results)),flush=True)
 return results,dictrows

def parse_hea(path):
 lines=Path(path).read_text('utf-8-sig',errors='replace').splitlines()
 if not lines:raise ValueError('EMPTY_HEADER')
 head=lines[0].split()
 if len(head)<4:raise ValueError('INVALID_HEADER_MAIN')
 rid=head[0];leads=int(head[1]);fs=float(re.split(r'[/()]',head[2])[0]);nsamp=int(head[3])
 fields={}
 for line in lines[1:]:
  m=re.match(r'^#\s*([^:]+):\s*(.*?)\s*$',line)
  if m:fields[m.group(1).strip().casefold()]=m.group(2).strip()
 return rid,leads,fs,nsamp,fields

def scan_cinc(raw,files):
 import numpy as np
 from scipy.io import loadmat
 byrel={x['rel']:Path(raw)/x['rel'] for x in files}
 headers=sorted((p for rel,p in byrel.items() if rel.endswith('.hea')),key=lambda p:p.as_posix())
 out=[]
 for i,p in enumerate(headers,1):
  rel=p.relative_to(Path(raw)/'CinC2021_v1.0.3').as_posix()
  arm=rel.split('/')[1]
  local_id=p.stem
  rid=arm+':'+local_id
  age=sex='';pid='';duration='';nleads='';fs='';af=afl=False;ok=False;err='';site='';year=''
  sha='';hashstat='NOT_AVAILABLE'
  try:
   headid,leads,freq,nsamp,fields=parse_hea(p)
   if headid!=local_id:raise ValueError('HEADER_RECORD_ID_MISMATCH')
   nleads=str(leads);fs=format(freq,'.6g');duration=format(nsamp/freq,'.6f')
   age=fields.get('age','');sex=fields.get('sex','');pid=fields.get('patientid','')
   site=fields.get('site','');year=fields.get('year','')
   af,afl,ok=label_cinc(fields.get('dx',''))
   if not ok:err='MISSING_OR_INVALID_DX'
   if leads!=12 or nsamp<=0 or freq<=0:ok=False;err='SIGNAL_HEADER_INVALID'
   mat=p.with_suffix('.mat')
   if not mat.is_file():ok=False;err='MAT_SIGNAL_MISSING'
   else:
    d=loadmat(mat,mat_dtype=True)
    if 'val' not in d:raise ValueError('MAT_SIGNAL_VAL_MISSING')
    x=np.asarray(d['val'])
    if x.shape!=(leads,nsamp) or not np.issubdtype(x.dtype,np.integer):
     raise ValueError('MAT_SHAPE_OR_DTYPE_MISMATCH')
    sha=raw_signal_digest(x.T);hashstat='CANONICAL_T01_DIGITAL_SHA256'
  except Exception as e:
   ok=False;err=err or ('INPUT_READ_ERROR_'+type(e).__name__)
  out.append(base_row('CinC_'+arm,rid,pid,af,afl,ok,age,sex,fs,duration,nleads,
     '/'.join(rel.split('/')[:-1]),sha,hashstat,site=site,year=year,error=err))
  if i%2000==0:print('T07_CINC_LABEL_PROGRESS='+str(i)+'/'+str(len(headers)),flush=True)
 print('T07_CINC_LABEL_SCAN_PASS records='+str(len(out)),flush=True)
 return out

def scan_mimic(raw,files):
 data={x['name']:Path(raw)/x['rel'] for x in files}
 for name in ('record_list.csv','machine_measurements.csv'):
  if name not in data:raise RuntimeError('T07_MIMIC_METADATA_FILE_MISSING '+name)
 measures={}
 for i,r in enumerate(read_csv(data['machine_measurements.csv']),1):
  key=str(r.get('study_id','')).strip()
  if not key or key in measures:raise RuntimeError('T07_MIMIC_INVALID_OR_DUPLICATE_MACHINE_STUDY_ID '+key)
  measure=label_mimic([r.get('report_'+str(j),'') for j in range(18)])
  measures[key]=(measure,r.get('subject_id',''),r.get('ecg_time',''),r.get('cart_id',''))
  if i%200000==0:print('T07_MIMIC_MACHINE_READ_PROGRESS='+str(i),flush=True)
 output=[];ids=set()
 for i,r in enumerate(read_csv(data['record_list.csv']),1):
  study=str(r.get('study_id','')).strip();pid=str(r.get('subject_id','')).strip()
  if not study or study in ids:raise RuntimeError('T07_MIMIC_INVALID_OR_DUPLICATE_STUDY '+study)
  ids.add(study)
  rawm=measures.get(study)
  if rawm is not None:
   z,mpid,date,cart=rawm
   if mpid and pid and str(mpid).strip()!=pid:raise RuntimeError('T07_MIMIC_PATIENT_CONFLICT '+study)
  else:z=label_mimic([]);date='';cart=''
  year='' # Shifted timestamps cannot be treated as acquisition year; do not invent.
  path_raw=str(r.get('path','')).replace('\\','/')
  path_parts=path_raw.split('/')
  source_folder=('MIMIC_META/'+path_parts[1]) if len(path_parts)>1 and path_parts[0]=='files' and re.fullmatch(r'p\d{4}',path_parts[1]) else 'METADATA_ONLY'
  out=base_row('MIMIC_IV_ECG',study,pid,z['af'],z['afl'],z['valid'],
       age=r.get('age',''),sex=r.get('sex',''),fs=500,duration='10.0',leads=12,
       source=source_folder,sha='',hashstat='NOT_ASSESSABLE_NO_WAVEFORMS',
       site=r.get('site','') or ('MACHINE_CART:'+str(cart) if cart else ''),year=year,
       error='' if z['valid'] else 'MISSING_MACHINE_REPORT',ambiguity=z)
  output.append(out)
  if i%200000==0:print('T07_MIMIC_RECORD_LIST_PROGRESS='+str(i),flush=True)
 unmatched=len(set(measures)-ids)
 print('T07_MIMIC_LABEL_SCAN_PASS records='+str(len(output))+' machine_without_record='+str(unmatched),flush=True)
 return output,unmatched
