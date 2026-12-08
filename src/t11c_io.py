import argparse,csv,hashlib,json,math,os,re,sys,time,traceback
from pathlib import Path
import numpy as np
SEED=20261120
PIN='78eb3227f682bc6ddb8545d4d8431e50c34c6e97baede64bf420079b4d0c5158'
def req(v,m):
    if not v: raise RuntimeError('T11C_'+m)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p,cols):
    req(p.is_file(),'MISSING '+str(p))
    with p.open(encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f);req(set(cols.split())<=set(r.fieldnames or []),'SCHEMA '+str(p)+' '+str(r.fieldnames));rows=list(r)
    print('T11C_INPUT',p,len(rows),r.fieldnames,flush=True);return rows
def unique(rows,key='record_id'):
    d={r[key]:r for r in rows};req(len(d)==len(rows) and '' not in d,'DUPLICATE_ID '+key);return d
def safe(base,rel):
    p=(base/rel).resolve();req(p.is_relative_to(base.resolve()),'PATH_ESCAPE '+str(p));return p
def manifest(folder,pin=None):
    p=folder/'MANIFEST.sha256';h=sha(p);req(pin is None or h==pin,'MANIFEST_PIN '+str(p));seen=set()
    for line in p.read_text(encoding='utf-8-sig').splitlines():
        m=re.fullmatch(r'([a-fA-F0-9]{64})\s+\*?(.+)',line);req(m is not None,'MANIFEST_FORMAT');q=safe(folder,m[2]);req(q not in seen and sha(q)==m[1].lower(),'MANIFEST_ENTRY '+str(q));seen.add(q)
    req(bool(seen),'EMPTY_MANIFEST');print('T11C_MANIFEST_PASS',folder,h,flush=True);return h
def split(rows):
    out=[]
    for a in (0,1):
        rs=sorted((r for r in rows if int(r['af'])==a),key=lambda r:hashlib.sha256(('A03-A8-CPSC-v1'+r['record_id']).encode()).hexdigest());n=len(rs)
        for i,r in enumerate(rs):out.append(dict(r,split='train' if i<math.floor(.8*n) else 'val' if i<math.floor(.8*n)+math.floor(.1*n) else 'internal_test'))
    req(len(out)==len(rows),'SPLIT_COVERAGE');return sorted(out,key=lambda r:r['record_id'])
def scope(r,allowed,forbidden):
    req(r['record_id'] in allowed and r['record_id'] not in forbidden and r['split'] in ('train','val','calibration'),'TEST_OR_UNAUTHORIZED_BLOCKED')
def scaler(rows,reader):
    n=np.zeros(12,np.int64);s=np.zeros(12);ss=np.zeros(12)
    for r in rows:
        req(r['split']=='train','SCALER_NONTRAIN');x=np.asarray(reader(r),dtype=np.float32);x=np.where(np.isfinite(x),x,np.float32(np.nan));x=x-np.nanmedian(x,axis=0);ok=np.isfinite(x);v=np.where(ok,x,0).astype(np.float64);n+=ok.sum(0);s+=v.sum(0);ss+=(v*v).sum(0)
    req(np.all(n>0),'SCALER_EMPTY_LEAD');mean=s/n;sd=np.sqrt(np.maximum(ss/n-mean**2,0));req(np.all(sd>0),'SCALER_ZERO_SD');return dict(mean=mean.tolist(),sd=sd.tolist(),fit_split='train',fit_ids_sha256=hashlib.sha256('\n'.join(r['record_id'] for r in rows).encode()).hexdigest(),n_records=len(rows))
def write_csv(p,rows):
    req(bool(rows),'EMPTY_OUTPUT '+str(p));tmp=p.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    os.replace(tmp,p)
def dump(p,obj):p.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n',encoding='utf-8')
def stem_for(raw,r,ds):
    if ds=='LSAS':base=raw/'LSAS-ECG_ecg-arrhythmia_v1.0.0';rel=r['record_id'];ext='.mat'
    elif ds=='MIMIC':base=raw/'MIMIC_IV_ECG_v1.0';rel=r['waveform_path'];ext='.dat'
    else:
        base=raw/'CinC2021_v1.0.3';folder=r['source_folder'];rid=r['record_id'].split(':')[-1];req(re.fullmatch(r'[A-Za-z0-9_-]+',rid) is not None,'BAD_CINC_ID');req(re.fullmatch(r'training/(?:cpsc_2018(?:_extra)?|georgia)(?:/[A-Za-z0-9_-]+)*',folder) is not None,'BAD_SOURCE_FOLDER '+folder);rel=folder+'/'+rid;ext='.mat'
    p=safe(base,rel)
    for e in ('.hea',ext):req(safe(base,rel+e).is_file(),'MISSING_WAVEFORM '+str(p)+e)
    return p,ext

def physical(raw,r,ds,t08,allowed,forbidden):
    import wfdb
    scope(r,allowed,forbidden)
    if ds in ('SPH','GEORGIA'):return t08.waveform(r,ds,raw,allowed,forbidden)
    p,ext=stem_for(raw,r,ds);h=wfdb.rdheader(str(p));req(all(z==p.name+ext for z in h.file_name),'HEADER_PATH '+str(p));req(h.fs==500 and h.n_sig==12 and h.sig_len>=5000,'HEADER_SHAPE '+str(p));idx=t08.checked_lead_order(h.sig_name);req(np.isfinite(h.adc_gain).all() and np.all(np.asarray(h.adc_gain)!=0),'GAIN')
    if ds=='CPSC':
        d=wfdb.rdrecord(str(p),physical=False);req(t08.canonical_digital_hash(d.d_signal)==r['signal_sha256'],'CPSC_DIGITAL_HASH '+r['record_id'])
    x=wfdb.rdrecord(str(p),physical=True,sampto=5000,return_res=32);a=np.asarray(x.p_signal[:,idx],np.float32);units=[str(x.units[j]).strip().lower().replace('μ','u').replace('µ','u') for j in idx];f={'mv':1.,'uv':.001,'v':1000.};req(all(u in f for u in units),'UNIT');a*=np.asarray([f[u] for u in units],np.float32);req(a.shape==(5000,12),'SHAPE');return a

