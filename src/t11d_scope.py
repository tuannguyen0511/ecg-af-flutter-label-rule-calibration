"""All waveform access is confined to two source-test namespaces."""
import csv, hashlib, json, re, os
from pathlib import Path
import numpy as np

def req(v,m):
    if not v:raise RuntimeError('T11D_'+m)
def sha(p):
    req(p.is_file(),'MISSING '+str(p))
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p,cols):
    req(p.is_file(),'MISSING '+str(p))
    with p.open(encoding='utf-8-sig',newline='') as f:
        d=csv.DictReader(f);req(set(cols.split())<=set(d.fieldnames or []),'SCHEMA '+str(p)+' actual='+str(d.fieldnames));rows=list(d)
    req(bool(rows),'EMPTY '+str(p));print('T11D_INPUT',p,len(rows),d.fieldnames,flush=True);return rows
def unique(rows,key):
    d={r[key]:r for r in rows};req(len(d)==len(rows) and '' not in d,'DUPLICATE_OR_EMPTY_ID '+key);return d
def binary(x):
    req(str(x).strip() in ('0','1','0.0','1.0'),'NONBINARY '+str(x));return int(float(x))
def checked_path(base,rel):
    p=base/rel;req(p.resolve().is_relative_to(base.resolve()),'PATH_ESCAPE '+str(p));return p

def source_stem(raw,row,allowed):
    source=row.get('source');rid=row.get('record_id');req(source in ('CPSC','PTBXL') and (source,rid) in allowed,'UNAUTHORIZED_SOURCE_ID '+str((source,rid)))
    if source=='CPSC':
        req(row.get('split')=='internal_test','CPSC_SPLIT');folder=row['source_folder'];rid0=rid.split(':')[-1]
        req(re.fullmatch(r'training/cpsc_2018(?:_extra)?(?:/[A-Za-z0-9_-]+)*',folder) is not None and re.fullmatch(r'[A-Za-z0-9_-]+',rid0) is not None,'CPSC_PATH_SCHEMA');base=raw/'CinC2021_v1.0.3';rel=folder+'/'+rid0;ext='.mat'
    else:
        req(row.get('split')=='fold10' and row.get('fold')==10,'PTB_SPLIT');base=raw/'PTB-XL_v1.0.3/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3';rel=row['filename_hr'];ext='.dat'
        req(re.fullmatch(r'records500/\d+/\d+_hr',rel) is not None and int(Path(rel).name.split('_')[0])==int(rid),'PTB_PATH_SCHEMA')
    req(base.resolve().is_relative_to(raw.resolve()),'SOURCE_ROOT_ESCAPE')
    # Reject junction/symlink aliases into another cohort, even within raw.
    req(base.resolve()==base.absolute(),'SOURCE_ROOT_ALIAS '+str(base))
    p=checked_path(base,rel)
    for e in ('.hea',ext):
        q=checked_path(base,rel+e);req(q.is_file() and q.resolve()==q.absolute(),'SOURCE_FILE_MISSING_OR_ALIAS '+str(q))
    return p,ext

def read_wave(raw,row,allowed,checked_lead_order,canonical_digital_hash):
    p,ext=source_stem(raw,row,allowed)
    import wfdb
    h=wfdb.rdheader(str(p));req(h.fs==500 and h.n_sig==12 and h.sig_len>=5000 and len(h.file_name)==12 and all(z==p.name+ext for z in h.file_name),'HEADER '+str(p));ix=checked_lead_order(h.sig_name);req(np.isfinite(h.adc_gain).all() and np.all(np.asarray(h.adc_gain)!=0),'GAIN '+str(p))
    if row['source']=='CPSC':
        d=wfdb.rdrecord(str(p),physical=False);req(canonical_digital_hash(d.d_signal)==row['signal_sha256'],'CPSC_DIGITAL_HASH '+row['record_id'])
    rec=wfdb.rdrecord(str(p),physical=True,sampto=5000,return_res=32);x=np.asarray(rec.p_signal[:,ix],np.float32);units=[str(rec.units[j]).strip().lower().replace('μ','u').replace('µ','u') for j in ix];f={'mv':1.,'uv':.001,'v':1000.};req(all(v in f for v in units),'UNIT');x*=np.asarray([f[v] for v in units],np.float32);req(x.shape==(5000,12),'SHAPE');return x

def refuse_existing(out,report):
    req(not out.exists() and not out.is_symlink() and not report.exists() and not report.is_symlink(),'OUTPUT_OR_OPEN_RECEIPT_EXISTS_STOP (no repeat inference)')
def begin_once(out,report,receipt):
    refuse_existing(out,report);out.mkdir(parents=False,exist_ok=False)
    # mkdir is the exclusive reservation; any interrupted run is blocked.
    with (out/'SOURCE_TEST_OPENED.json').open('x',encoding='utf-8') as f:
        json.dump(receipt,f,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
