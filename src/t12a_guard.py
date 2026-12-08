"""Strict one-time MIMIC boundary and receipt validation."""
import csv,hashlib,os,re,datetime,io
from pathlib import Path

def req(v,msg):
    if not v: raise RuntimeError('T12A_'+msg)
def log(*a):print(*a,flush=True)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def digest(b):return hashlib.sha256(b).hexdigest()
def safe(base,rel):
    rel=str(rel).replace('\\','/');p=base/rel
    req(not Path(rel).is_absolute() and ':' not in rel and '..' not in rel.split('/') and p.resolve().is_relative_to(base.resolve()),'PATH_ESCAPE '+rel)
    return p

def read(p,fields):
    with p.open(encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f);req(set(fields.split())<=set(r.fieldnames or []),'SCHEMA '+str(p)+' '+str(r.fieldnames));return list(r)
def unique(rows,key):
    d={r[key]:r for r in rows};req(len(d)==len(rows) and '' not in d,'DUPLICATE_ID '+key);return d

def entries(p,receipt=False):
    out={}
    for line in p.read_text(encoding='utf-8-sig').splitlines():
        m=re.fullmatch(r'([a-fA-F0-9]{64})\s+\*?(.+)',line)
        if not m:
            req(receipt and '=' in line,'MANIFEST_FORMAT '+str(p));continue
        rel=m[2].replace('\\','/');req(rel not in out,'DUPLICATE_HASH '+rel);out[rel]=m[1].lower()
    req(out,'EMPTY_HASH_LIST '+str(p));return out

def verify_manifest(root,folder,pin=None):
    p=folder/'MANIFEST.sha256';h=sha(p);req(pin is None or h==pin,'MANIFEST_PIN '+str(p));res={p.relative_to(root).as_posix():h}
    for rel,v in entries(p).items():
        f=safe(folder,rel);req(f.is_file() and not f.is_symlink() and sha(f)==v,'MANIFEST_MEMBER '+str(f));res[f.relative_to(root).as_posix()]=v
    log('T12A_MANIFEST_PASS',folder,h,len(res)-1);return res

def verify_receipt(root,p,count=27):
    ent=entries(p,True);req(len(ent)==count,'PRE_FREEZE_COUNT '+str(len(ent)))
    for rel,h in ent.items():req(sha(safe(root,rel))==h,'PRE_FREEZE_HASH '+rel)
    log('T12A_PRE_FREEZE_HASHES_PASS',len(ent));return ent

def check_snapshot(root,snapshot):
    for rel,h in snapshot.items():req(sha(safe(root,rel))==h,'FROZEN_DRIFT '+rel)

def new_file(p,b):
    with p.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())

def csv_blob(rows):
    req(bool(rows),'EMPTY_CSV');s=io.StringIO(newline='');w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows);return s.getvalue().encode()

def refuse(out,report):
    req(not report.exists() and not out.exists(),'OUTPUT_OR_TEST_RECEIPT_EXISTS_STOP (including scores_mimic_test*.csv)')

def begin_once(out,report,snapshot,ids):
    refuse(out,report);out.mkdir(exist_ok=False);new_file(out/'mimic_test_subject_ids.txt',ids)
    rec=('UTC='+utc()+'\nAPPROVAL=ONE_TIME_MIMIC_TEST_ONLY_20261129\nTEST_OPENED=NO\n'+''.join(f'{h}  {rel}\n' for rel,h in sorted(snapshot.items()))+f'{digest(ids)}  outputs/T12A/mimic_test_subject_ids.txt\n').encode()
    p=out/'FREEZE_RECEIPT.txt';new_file(p,rec);req(p.read_bytes()==rec,'FREEZE_RECEIPT_READBACK');log('T12A_FREEZE_RECEIPT_SHA256',sha(p));return sha(p)

def open_once(out,freeze_hash):
    p=out/'FREEZE_RECEIPT.txt';req(sha(p)==freeze_hash and not list(out.glob('scores_mimic_test*.csv')),'FREEZE_OR_SCORES_GATE')
    flag=out/'TEST_OPENED.flag';new_file(flag,('COHORT=MIMIC\nTEST_OPENED=YES\nTEST_OPENED_UTC='+utc()+'\nFREEZE_RECEIPT_SHA256='+freeze_hash+'\nTEST_REOPEN_FORBIDDEN=YES\n').encode());log('T12A_TEST_OPENED=YES COHORT=MIMIC TEST_REOPEN_FORBIDDEN=YES')

class WaveScope:
    def __init__(self,raw,locked,inventory,flag):self.raw=raw;self.locked=locked;self.inventory=inventory;self.flag=flag;self.seen=set()
    def stem(self,r):
        rid=r['subject_id'];req(rid in self.locked and r==self.locked[rid] and r['split']=='test','UNAUTHORIZED_RECORD');rel=r['waveform_path'];study=r['study_id'];req(re.fullmatch(r'\d+',rid) and re.fullmatch(r'\d+',study) and rel==f'files/p{rid[:4]}/p{rid}/s{study}/{study}','MIMIC_PATH_ID_MISMATCH '+rid)
        for e in ('.hea','.dat'):
            p=safe(self.raw,rel+e);v=self.inventory.get(rel+e);req(v is not None and p.is_file() and p.resolve()==p.absolute() and p.stat().st_size==int(v['bytes']),'WAVEFORM_FILE '+rel+e)
        return self.raw/rel
    def read(self,r,lead_order,wfdb):
        import numpy as np
        p=self.stem(r);rid=r['subject_id'];req(self.flag.is_file() and rid not in self.seen,'TEST_NOT_OPEN_OR_ALREADY_READ');self.seen.add(rid)
        for e in ('.hea','.dat'):req(sha(p.with_suffix(e))==self.inventory[r['waveform_path']+e]['sha256'],'RAW_SHA '+rid+e)
        h=wfdb.rdheader(str(p));req(h.file_name and all(z==p.name+'.dat' for z in h.file_name) and h.fs==500 and h.n_sig==12 and h.sig_len>=5000,'HEADER '+rid);idx=lead_order(h.sig_name);g=np.asarray(h.adc_gain,dtype=np.float32);req(np.isfinite(g).all() and np.all(g!=0),'GAIN '+rid)
        rec=wfdb.rdrecord(str(p),physical=True,sampto=5000,return_res=32);x=np.asarray(rec.p_signal[:,idx],dtype=np.float32);units=[str(rec.units[j]).strip().lower().replace('μ','u').replace('µ','u') for j in idx];f={'mv':1.,'uv':.001,'v':1000.};req(all(u in f for u in units),'UNIT '+rid);x*=np.asarray([f[u] for u in units],np.float32);req(x.shape==(5000,12),'SHAPE '+rid);return x.copy()
