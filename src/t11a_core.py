"""T11A download and cohort utilities. No inference on test records."""
import csv, hashlib, os, re, subprocess, concurrent.futures, shutil, json
from pathlib import Path
from collections import Counter, defaultdict
BASE='https://physionet.org/files/mimic-iv-ecg/1.0/'
SALT='A03-EXT-MIMIC-v1'
CATS=('AF_only','AFL_only','neither')
FIELDS='subject_id selected_study_id selected_ecg_time selection_status n_subject_records n_records_missing_ecg_time category af afl machine_label_unreadable waveform_path sha256sums_hea_listed sha256sums_dat_listed waveform_bytes waveform_byte_status'.split()
def check(ok,msg):
    if not ok: raise RuntimeError('T11A_'+msg)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(p,fields=()):
    with open(p,encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f);check(set(fields)<=set(r.fieldnames or []),'SCHEMA '+str(p));return list(r)
def write(p,rows,fields=None):
    p=Path(p);tmp=p.with_name(p.name+'.tmp');check(not p.is_symlink() and not tmp.is_symlink(),'OUTPUT_SYMLINK')
    with open(tmp,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]),lineterminator='\n',extrasaction='ignore');w.writeheader();w.writerows(rows)
    if p.exists():
        check(sha(p)==sha(tmp),'IMMUTABLE_OUTPUT_MISMATCH '+p.name);tmp.unlink()
    else:os.replace(tmp,p)
def bit(v):
    v=str(v).strip().lower();check(v in ('0','1','true','false','yes','no'),'INVALID_BINARY '+v);return int(v in ('1','true','yes'))
def safe(raw,rel):
    check(re.fullmatch(r'files/p\d+/p\d+/s\d+/\d+\.(hea|dat)',rel) is not None,'UNSAFE_REL '+rel)
    p=raw/rel;check(p.resolve().is_relative_to(raw.resolve()),'PATH_ESCAPE');return p

def parse_sums(p,selected=None):
    d={}
    with p.open(encoding='utf-8-sig') as f:
        for line in f:
            if not line.strip():continue
            m=re.fullmatch(r'([0-9a-fA-F]{64})\s+\*?(.+)',line.strip());check(m is not None,'BAD_OFFICIAL_SUM')
            h,n=m.groups();n=n.removeprefix('./')
            if selected is not None and n not in selected:continue
            check(n not in d,'DUPLICATE_OFFICIAL_PATH');d[n]=h.lower()
    return d

def inventory(rows,raw,sums):
    ids=set();paths=set();jobs=[]
    for r in rows:
        sid=r['subject_id'];study=r['selected_study_id'];stem=r['waveform_path'];check(sid.isdigit() and study.isdigit() and sid not in ids,'SUBJECT_OR_STUDY_ID');ids.add(sid)
        check(re.fullmatch(r'files/p\d+/p'+sid+r'/s'+study+'/'+study,stem) is not None,'STEM_ID_MISMATCH '+stem)
        for ext in ('hea','dat'):
            rel=stem+'.'+ext;safe(raw,rel);check(rel not in paths and rel in sums,'MISSING_OR_DUPLICATE_CHECKSUM '+rel);paths.add(rel);jobs.append((rel,sums[rel]))
    return jobs

def curl(args):
    return subprocess.run(['curl.exe','--disable','--silent','--show-error','--fail','--location','--proto','=https','--proto-redir','=https','--connect-timeout','20','--header','Accept-Encoding: identity',*args],capture_output=True,text=True,encoding='utf-8',errors='replace')
def head(job):
    rel,h=job;r=curl(['--head','--max-time','90','--retry','5','--retry-delay','1',BASE+rel]);check(r.returncode==0,'HEAD_FAILED '+rel+' '+r.stderr[:250]);blocks=re.split(r'\r?\n\r?\n',r.stdout.strip());last=blocks[-1];check(re.match(r'HTTP/[^ ]+ 200(?:\s|$)',last) is not None,'HEAD_HTTP_STATUS '+rel);m=re.findall(r'(?im)^content-length:\s*(\d+)\s*$',last);check(len(m)==1 and int(m[0])>0,'HEAD_LENGTH '+rel);return dict(path=rel,sha256=h,bytes=int(m[0]))
def verified(p,h,n):return p.is_file() and not p.is_symlink() and p.stat().st_size==n and sha(p)==h

def fetch(raw,r):
    rel=r['path'];h=r['sha256'];n=int(r['bytes']);p=safe(raw,rel);p.parent.mkdir(parents=True,exist_ok=True);check(not p.is_symlink(),'RAW_SYMLINK')
    if verified(p,h,n):return dict(path=rel,status='EXISTING_VERIFIED',bytes=n,reason='')
    part=p.with_name(p.name+'.t11a_part');check(not part.is_symlink(),'PART_SYMLINK')
    # Preserve pre-existing corrupt final file until a replacement has been verified.
    reason='';check(not part.is_symlink(),'PART_SYMLINK')
    for attempt in range(2):
        if verified(part,h,n):os.replace(part,p);return dict(path=rel,status='DOWNLOADED_VERIFIED',bytes=n,reason='')
        if part.exists() and part.stat().st_size>=n:part.unlink()
        x=curl(['--max-time','900','--retry','5','--retry-delay','1','--continue-at','-','--output',str(part),BASE+rel])
        if verified(part,h,n):os.replace(part,p);return dict(path=rel,status='DOWNLOADED_VERIFIED',bytes=n,reason='')
        reason='curl_rc='+str(x.returncode)+' checksum_or_size_mismatch'
        # A transport failure with incomplete bytes remains resumable on a new run.
        if x.returncode!=0 and (not part.exists() or part.stat().st_size<n):break
        # Completed but corrupt transfer: exactly one clean redownload.
        if attempt==0 and part.exists():part.unlink()
    return dict(path=rel,status='FAILED',bytes=n,reason=reason)

def parallel(fn,items,tag):
    # bounded active tasks (no 322k Future objects)
    result=[];it=iter(items)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        pending={pool.submit(fn,x) for x in __import__('itertools').islice(it,8)}
        while pending:
            done,pending=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
            for f in done:
                result.append(f.result());x=next(it,None)
                if x is not None:pending.add(pool.submit(fn,x))
                if len(result)%5000==0:print(f'T11A_{tag}={len(result)}/{len(items)}',flush=True)
    return sorted(result,key=lambda x:x['path'])
def split_rows(rows):
    out=[];check(len({r['subject_id'] for r in rows})==len(rows),'DUPLICATE_SUBJECT')
    for cat in CATS:
        sub=sorted((r for r in rows if r['category']==cat),key=lambda r:(hashlib.sha256((SALT+r['subject_id']).encode()).hexdigest(),r['subject_id']))
        out.extend(dict(r,split='calibration' if i<len(sub)//2 else 'test') for i,r in enumerate(sub))
    check(len(out)==len(rows),'SPLIT_COVERAGE');return sorted(out,key=lambda r:r['subject_id'])
def scope(r,allowed,forbidden):check(r['split']=='calibration' and r['record_id'] in allowed and r['record_id'] not in forbidden,'TEST_WAVEFORM_BLOCKED')
def score_check(rows,allowed,forbidden):
    ids={r['record_id'] for r in rows};check(len(ids)==len(rows) and ids==allowed and not ids&forbidden,'SCORE_SCOPE')
def duplicate_ids(rows,external):
    groups=defaultdict(list)
    for r in rows:groups[r['digital_hash']].append(r['subject_id'])
    return {sid for h,ids in groups.items() if len(ids)>1 or h in external for sid in ids}
