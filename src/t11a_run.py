"""T11A end-to-end: acquisition, digital-hash cohort lock, CALIBRATION-only scoring.
No physical conversion, RR features, model inference or waveform reads of test IDs
occur after the cohort lock. Resume verifies file bytes only for locked test IDs.
"""
from __future__ import annotations
import argparse, collections, csv, hashlib, json, os, shutil, subprocess, sys, time, traceback, contextlib
from datetime import datetime, timezone
from pathlib import Path
from t11a_core import (check,sha,read,write,bit,safe,head,fetch,parallel,verified,split_rows,scope,score_check,duplicate_ids,CATS)
from t11a_preflight import preflight, registry_edit
from t11a_pipeline import get_pipeline,load_models,header_guard,calibration_waveform

SPLIT_FIELDS=['subject_id','study_id','waveform_path','category','y_AF','y_ALL','split']
HASH_FIELDS=['subject_id','study_id','waveform_path','readable','n_leads','fs_hz','n_samples','digital_hash','raw_array_hash','reason']
QC_FIELDS=['record_id','category','nan','flat','clipping','nonfinite','qrs_fail','scaled_nonfinite']
EXPECTED_CONFIG={'project_id':'NCHU_5090_A03','task_id':'T11A','expected_subjects':161352,'expected_files':322704,'max_download_bytes':40000000000,'minimum_free_multiplier':3,'workers':8,'retries':5,'checksum_redownloads':1,'split_salt':'A03-EXT-MIMIC-v1','calibration_batch_size':64,'checkpoint_subjects':2048,'seed':20261120,'test_waveform_access_after_lock':False}

def stamp():return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
def utc():return datetime.now(timezone.utc).isoformat()
def digest_obj(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def stable(p,data):
    p=Path(p);check(not p.is_symlink(),'OUTPUT_SYMLINK '+p.name)
    if p.exists():check(p.is_file() and p.read_bytes()==data,'OUTPUT_CHANGED '+p.name);return
    tmp=p.with_name(p.name+'.tmp');check(not tmp.is_symlink(),'TEMP_SYMLINK');tmp.write_bytes(data);os.replace(tmp,p)
def json_write(p,x):stable(p,(json.dumps(x,sort_keys=True,indent=2)+'\n').encode())
def load_json(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def checkpoint_write(p,rows,fields):
    write(p,rows,fields);stable(p.with_name(p.name+'.sha256'),(sha(p)+'\n').encode('ascii'))
def checkpoint_read(p,fields):
    side=p.with_name(p.name+'.sha256');check(side.is_file() and side.read_text(encoding='ascii').strip()==sha(p),'CHECKPOINT_HASH_MISMATCH '+p.name);return read(p,fields)
@contextlib.contextmanager
def run_lock(out):
    p=out/'.run.lock';check(not p.is_symlink(),'LOCK_SYMLINK')
    with p.open('a+b') as f:
        if p.stat().st_size==0:f.write(b'0');f.flush()
        f.seek(0)
        try:
            if os.name=='nt':
                import msvcrt;msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl;fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as e:raise RuntimeError('T11A_CONCURRENT_RUN_BLOCKED') from e
        try:yield
        finally:
            f.seek(0)
            if os.name=='nt':msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f.fileno(),fcntl.LOCK_UN)

def hash_map(root):
    # All prior source/test/config/protocol files plus weights and the exact upstream checkout.
    result={}
    for dirname in ('src','tests','configs','plan','models/T04','cache/T04/upstream/ecg_ptbxl_benchmarking'):
        for p in sorted((root/dirname).rglob('*')):
            if not p.is_file() or any(q in ('__pycache__','.pytest_cache','.git') for q in p.parts) or p.suffix in ('.pyc','.pyo'):continue
            check(not p.is_symlink(),'FROZEN_SYMLINK '+str(p));result[p.relative_to(root).as_posix()]=sha(p)
    for task in ('T01','T02','T03','T04','T05','T06','T07','T07b','T08','T09','T10','T10A','T10B','T10C'):
        folder=root/'outputs'/task
        if folder.is_dir():
            # T10 subtask acceptance is Director-controlled; do not require a manifest
            # for an unfinished T10 subtask, but record any existing manifest.
            p=folder/'MANIFEST.sha256'
            if p.is_file():result[p.relative_to(root).as_posix()]=sha(p)
    return result

def run_tests(root):
    p=root/'tests/test_t11a_safety.py';env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(root/'src'),T11A_REQUIRE_FROZEN='1')
    r=subprocess.run([sys.executable,'-B',str(p)],cwd=root,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
    print(r.stdout,flush=True);print(r.stderr,flush=True);check(r.returncode==0,'SYNTHETIC_TESTS_FAILED');print('T11A_SYNTHETIC_TESTS_PASS=YES',flush=True)

def ensure_state(out,root,raw,rows,jobs,sources,ambiguous,pipeline_audit):
    state={'project_id':'NCHU_5090_A03','task_id':'T11A','frozen':hash_map(root),
           'metadata':{x:sha(raw/x) for x in ('SHA256SUMS.txt','record_list.csv','machine_measurements.csv')},
           'earliest_sha256':sha(root/'outputs/T07b/mimic_earliest_by_subject.csv'),'hash_sources':sources,
           'ambiguous_study_ids':sorted(ambiguous),'job_inventory_digest':digest_obj(sorted(jobs)),'pipeline_audit':pipeline_audit}
    json_write(out/'input_receipt.json',state);return state

def head_sizes(out,jobs):
    full=out/'download_sizes.csv';fields=['path','sha256','bytes'];expected=dict(jobs)
    if full.exists():
        rows=read(full,fields);check(len(rows)==len(jobs),'HEAD_CACHE_COUNT')
        check({r['path']:r['sha256'] for r in rows}==expected and all(int(r['bytes'])>0 for r in rows),'HEAD_CACHE_SCOPE')
        # A fresh probe is required even when reusing completed HEAD inventory.
        probe=head(jobs[0]);x=next(r for r in rows if r['path']==probe['path']);check(int(x['bytes'])==probe['bytes'],'REMOTE_LENGTH_CHANGED')
        print('T11A_HEAD_RESUME=COMPLETE NETWORK_PROBE=PASS',flush=True);return rows
    parts=out/'head_parts';parts.mkdir(exist_ok=True);rows=[];size=2048
    ordered=sorted(jobs)
    for start in range(0,len(ordered),size):
        block=ordered[start:start+size];p=parts/f'head_{start:06d}.csv'
        if p.exists():
            rr=checkpoint_read(p,fields);check(len(rr)==len(block) and {r['path']:r['sha256'] for r in rr}==dict(block) and all(int(r['bytes'])>0 for r in rr),'HEAD_CHECKPOINT_SCOPE '+p.name)
        else:
            rr=parallel(head,block,'HEAD_BLOCK');checkpoint_write(p,rr,fields)
        rows.extend(rr);print(f'T11A_HEAD_PROGRESS={len(rows)}/{len(jobs)}',flush=True)
    check(len(rows)==len(jobs) and {r['path']:r['sha256'] for r in rows}==expected,'HEAD_COMPLETE_SCOPE');write(full,rows,fields);return rows

def acquire(out,raw,sizes,locked):
    total=sum(int(r['bytes']) for r in sizes);free=shutil.disk_usage(raw).free
    print(f'T11A_HEAD_TOTAL_BYTES={total} FREE_BYTES={free} REQUIRED_FREE_BYTES={3*total}',flush=True)
    check(total<=40000000000,'DOWNLOAD_LIMIT_EXCEEDED')
    # Require 3x total free before downloading; after lock only verification is performed.
    prior=out/'download_status.csv'
    if not locked and not prior.exists():check(free>=3*total,'INSUFFICIENT_FREE_DISK')
    if prior.exists():
        # The immutable completed inventory includes official checksum and size proof.
        status=read(prior,('path','status','bytes','reason'));check(len(status)==len(sizes) and {r['path']:int(r['bytes']) for r in status}=={r['path']:int(r['bytes']) for r in sizes} and all(r['status'] in ('DOWNLOADED_VERIFIED','EXISTING_VERIFIED') for r in status),'DOWNLOAD_STATUS_SCOPE')
        # Raw file SHA-256 verification is explicitly permitted after lock; do not use WFDB.
        def verify_one(r):
            p=safe(raw,r['path']);return dict(path=r['path'],ok=verified(p,r['sha256'],int(r['bytes'])))
        results=parallel(verify_one,sizes,'FILE_HASH_RECHECK');bad=[r for r in results if not r['ok']]
        if bad:
            write(out/f'file_hash_failures_{stamp()}.csv',bad);raise RuntimeError('T11A_LOCKED_OR_VERIFIED_RAW_CHANGED count='+str(len(bad)))
        print('T11A_DOWNLOAD_RESUME=VERIFIED_ONLY',flush=True)
    else:
        check(not locked,'LOCK_WITHOUT_DOWNLOAD_RECEIPT')
        status=parallel(lambda r:fetch(raw,r),sizes,'DOWNLOAD')
        bad=[r for r in status if r['status']=='FAILED']
        if bad:
            write(out/f'download_failures_{stamp()}.csv',bad);raise RuntimeError('T11A_DOWNLOAD_FAILURES count='+str(len(bad)))
        write(prior,status,['path','status','bytes','reason'])
    downloaded=sum(r['status']=='DOWNLOADED_VERIFIED' for r in status);existing=len(status)-downloaded
    print(f'T11A_DOWNLOAD_PASS DOWNLOADED={downloaded} EXISTING_VERIFIED={existing} VERIFIED={len(status)}',flush=True)
    return total,downloaded,len(status)

@contextlib.contextmanager
def registry_handle(path):
    # Windows deny-share handle: no other process may open, replace or write
    # the registry while the current bytes are read and the row is inserted.
    check(path.is_file() and not path.is_symlink(),'REGISTRY_SYMLINK_OR_MISSING')
    if os.name=='nt':
        import ctypes, msvcrt
        from ctypes import wintypes
        k=ctypes.WinDLL('kernel32',use_last_error=True)
        create=k.CreateFileW
        create.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,wintypes.LPVOID,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
        create.restype=wintypes.HANDLE
        close=k.CloseHandle;close.argtypes=[wintypes.HANDLE];close.restype=wintypes.BOOL
        h=create(str(path),0xC0000000,0,None,3,0x80,None)
        check(h not in (None,ctypes.c_void_p(-1).value),'REGISTRY_EXCLUSIVE_OPEN_FAILED '+str(ctypes.get_last_error()))
        try:fd=msvcrt.open_osfhandle(h,os.O_RDWR|os.O_BINARY)
        except BaseException:close(h);raise
        with os.fdopen(fd,'r+b',buffering=0) as f:yield f
    else:
        import fcntl
        with path.open('r+b',buffering=0) as f:
            fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:yield f
            finally:fcntl.flock(f.fileno(),fcntl.LOCK_UN)

def register(registry,total):
    # Re-read under the exclusive handle immediately before insertion.
    with registry_handle(registry) as f:
        before=f.read();edit=registry_edit(registry,total,before)
        if edit is None:print('T11A_REGISTRY_ALREADY_REGISTERED=YES',flush=True);return
        _,offset,addition=edit;after=before[:offset]+addition+before[offset:]
        f.seek(0);check(f.read()==before,'REGISTRY_CONCURRENT_EDIT_RETRY')
        try:
            f.seek(offset);payload=addition+before[offset:]
            check(f.write(payload)==len(payload),'REGISTRY_SHORT_WRITE');f.flush();os.fsync(f.fileno())
            f.seek(0);check(f.read()==after,'REGISTRY_INSERT_VERIFY_FAIL')
        except BaseException:
            f.seek(0);f.write(before);f.truncate();f.flush();os.fsync(f.fileno());raise
    print('T11A_REGISTRY_APPEND_PASS=YES INSERT_IN_TABLE=YES ORIGINAL_BYTES_PRESERVED=YES',flush=True)

def hash_record(raw,r):
    import numpy as np,wfdb
    from t07b_common import canonical_digital_hash,raw_array_hash
    stem=safe(raw,r['waveform_path']+'.hea').with_suffix('');base=dict(subject_id=r['subject_id'],study_id=r['selected_study_id'],waveform_path=r['waveform_path'],readable=0,n_leads='',fs_hz='',n_samples='',digital_hash='',raw_array_hash='',reason='')
    try:
        h=wfdb.rdheader(str(stem));header_guard(stem,h)
        rec=wfdb.rdrecord(str(stem),physical=False)
    except Exception as e:
        # Unsafe header is a scope violation, not an ordinary unreadable record.
        if str(e).startswith('T11A_HEADER_DATA_PATH_MISMATCH'):raise
        base['reason']=type(e).__name__+': '+str(e)[:160];return base
    x=np.asarray(rec.d_signal);check(x.ndim==2 and x.shape==(int(rec.sig_len),int(rec.n_sig)) and x.size>0,'DIGITAL_SHAPE '+r['subject_id'])
    check(np.issubdtype(x.dtype,np.integer) and int(x.min())>=-32768 and int(x.max())<=32767,'INT16_DOMAIN '+r['subject_id'])
    # Canonical digital digest is the frozen T07b/T01 convention, not a new hash implementation.
    d=canonical_digital_hash(x);rawh=raw_array_hash(np.ascontiguousarray(x,dtype=np.int16))
    check(isinstance(d,str) and len(d)==64 and isinstance(rawh,str) and len(rawh)==64,'DIGITAL_HASH_FORMAT')
    base.update(readable=1,n_leads=int(rec.n_sig),fs_hz=float(rec.fs),n_samples=int(rec.sig_len),digital_hash=d,raw_array_hash=rawh)
    return base

def digital_inventory(out,raw,rows):
    check(not (out/'split_mimic.csv').exists() and not (out/'COHORT_LOCK.json').exists(),'DIGITAL_READ_AFTER_LOCK_FORBIDDEN')
    full=out/'digital_hash_inventory.csv';expected={r['subject_id']:r['selected_study_id'] for r in rows}
    if full.exists():
        rr=checkpoint_read(full,HASH_FIELDS);check(len(rr)==len(rows) and {r['subject_id']:r['study_id'] for r in rr}==expected,'HASH_CACHE_SCOPE');return rr
    folder=out/'hash_parts';folder.mkdir(exist_ok=True);rr=[];ordered=sorted(rows,key=lambda r:r['subject_id']);size=1024
    print('T11A_PRELOCK_DIGITAL_HASH_ONLY=YES PHYSICAL_WAVEFORM=NO MODEL_INFERENCE=NO',flush=True)
    for start in range(0,len(ordered),size):
        check(not (out/'split_mimic.csv').exists(),'DIGITAL_READ_AFTER_LOCK_FORBIDDEN')
        block=ordered[start:start+size];p=folder/f'hash_{start:06d}.csv'
        if p.exists():
            cur=checkpoint_read(p,HASH_FIELDS);check(len(cur)==len(block) and {r['subject_id']:r['study_id'] for r in cur}=={r['subject_id']:r['selected_study_id'] for r in block},'HASH_CHECKPOINT_SCOPE')
        else:
            cur=[hash_record(raw,r) for r in block];checkpoint_write(p,cur,HASH_FIELDS)
        rr.extend(cur);print(f'T11A_PRELOCK_DIGITAL_HASH_PROGRESS={len(rr)}/{len(rows)}',flush=True)
    checkpoint_write(full,rr,HASH_FIELDS);return checkpoint_read(full,HASH_FIELDS)

def make_lock(out,rows,hashes,digital,raw_array,ambiguous):
    from t04_common import pnull
    m={r['subject_id']:r for r in hashes};check(len(m)==len(rows) and set(m)=={r['subject_id'] for r in rows},'HASH_SUBJECT_COVERAGE')
    rr=[dict(r,**{k:v for k,v in m[r['subject_id']].items() if k not in ('subject_id','study_id','waveform_path')}) for r in rows]
    # All readable members contribute to duplicate detection, including subsequently
    # label-excluded records. Earlier frozen cohorts are not modified.
    readable=[r for r in rr if bit(r['readable'])]
    check(bool(readable),'NO_READABLE_RECORDS')
    dupe=duplicate_ids(readable,digital);rawmatch={r['subject_id'] for r in readable if r['raw_array_hash'] in raw_array};dupe|=rawmatch
    matchrows=[dict(subject_id=r['subject_id'],study_id=r['selected_study_id'],digital_hash=r['digital_hash'],raw_array_hash=r['raw_array_hash'],prior_digital_match=int(r['digital_hash'] in digital),prior_raw_array_match=int(r['subject_id'] in rawmatch)) for r in readable if r['subject_id'] in dupe]
    write(out/'duplicate_mimic_members.csv',matchrows,['subject_id','study_id','digital_hash','raw_array_hash','prior_digital_match','prior_raw_array_match'])
    flow=[]
    def stage(name,keep):
        nonlocal rr
        before=len(rr);rr=[r for r in rr if keep(r)];flow.append(dict(rule=name,n_removed=before-len(rr),n_remaining=len(rr)))
    stage('initial',lambda r:True)
    stage('readable',lambda r:bit(r['readable']))
    stage('12_leads',lambda r:int(r['n_leads'])==12)
    stage('500_Hz',lambda r:float(r['fs_hz'])==500)
    stage('native_duration_ge_10_s',lambda r:int(r['n_samples'])>=5000)
    stage('exclude_ambiguous_T07_study_id',lambda r:r['selected_study_id'] not in ambiguous)
    stage('exclude_machine_label_unreadable',lambda r:not bit(r['machine_label_unreadable']))
    stage('exclude_all_exact_duplicate_members',lambda r:r['subject_id'] not in dupe)
    check(bool(rr) and sum(r['n_removed'] for r in flow)+len(rr)==len(rows),'FLOW_CONSERVATION')
    work=[]
    for r in rr:
        a,b=bit(r['af']),bit(r['afl']);check(not(a and b),'UNEXPECTED_BOTH '+r['subject_id']);cat='AF_only' if a else 'AFL_only' if b else 'neither';check(r['category']==cat,'CATEGORY_MISMATCH '+r['subject_id'])
        work.append(dict(subject_id=r['subject_id'],study_id=r['selected_study_id'],waveform_path=r['waveform_path'],category=cat,y_AF=a,y_ALL=int(a or b)))
    split=split_rows(work);counts=[];null=[]
    for subset,rs in [('full',split),('calibration',[r for r in split if r['split']=='calibration']),('test',[r for r in split if r['split']=='test'])]:
        c=collections.Counter(r['category'] for r in rs);check(len(rs)>0 and sum(c.values())==len(rs),'EMPTY_SPLIT_OR_CATEGORY');counts.append(dict(subset=subset,N=len(rs),AF=c['AF_only'],AFL=c['AFL_only'],both=0,AF_only=c['AF_only'],AFL_only=c['AFL_only'],neither=c['neither'],AFL_gate='PASS' if c['AFL_only']>=30 else 'FAIL_DESCRIPTIVE_ONLY'))
        null.append(dict(subset=subset,**pnull([dict(af_rule_AF=r['y_AF'],af_rule_AFAFL=r['y_ALL']) for r in rs])))
    write(out/'flow_mimic.csv',flow);write(out/'split_counts_mimic.csv',counts);write(out/'p_null_mimic.csv',null)
    # Publish split only after digital-hash phase and all other lock metadata are complete.
    write(out/'split_mimic.csv',split,SPLIT_FIELDS)
    receipt={'project_id':'NCHU_5090_A03','task_id':'T11A','locked_utc':utc(),'test_opened':False,
             'input_receipt_sha256':sha(out/'input_receipt.json'),'split_sha256':sha(out/'split_mimic.csv'),
             'digital_hash_inventory_sha256':sha(out/'digital_hash_inventory.csv'),
             'flow_sha256':sha(out/'flow_mimic.csv'),'split_counts_sha256':sha(out/'split_counts_mimic.csv'),'p_null_sha256':sha(out/'p_null_mimic.csv'),
             'calibration_id_sha256':digest_obj(sorted(r['subject_id'] for r in split if r['split']=='calibration')),
             'test_id_sha256':digest_obj(sorted(r['subject_id'] for r in split if r['split']=='test'))}
    json_write(out/'COHORT_LOCK.json',receipt);print('T11A_COHORT_LOCK_PASS TEST_OPENED=NO '+json.dumps(counts,sort_keys=True),flush=True)
    return read(out/'split_mimic.csv',SPLIT_FIELDS)

def locked_rows(out):
    p=out/'COHORT_LOCK.json';check(p.is_file(),'SPLIT_WITHOUT_LOCK_RECEIPT_STOP_NO_WAVEFORM_READ')
    r=load_json(p);check(r['project_id']=='NCHU_5090_A03' and r['task_id']=='T11A' and r['test_opened'] is False,'LOCK_RECEIPT_CONTEXT')
    for k,f in [('input_receipt_sha256','input_receipt.json'),('split_sha256','split_mimic.csv'),('digital_hash_inventory_sha256','digital_hash_inventory.csv'),('flow_sha256','flow_mimic.csv'),('split_counts_sha256','split_counts_mimic.csv'),('p_null_sha256','p_null_mimic.csv')]:check(sha(out/f)==r[k],'LOCK_HASH_MISMATCH '+f)
    rows=read(out/'split_mimic.csv',SPLIT_FIELDS);cal={x['subject_id'] for x in rows if x['split']=='calibration'};test={x['subject_id'] for x in rows if x['split']=='test'}
    check(len(cal)+len(test)==len(rows) and not cal&test and digest_obj(sorted(cal))==r['calibration_id_sha256'] and digest_obj(sorted(test))==r['test_id_sha256'],'LOCK_ID_SCOPE')
    print(f'T11A_LOCK_VERIFIED CAL={len(cal)} TEST={len(test)} TEST_OPENED=NO',flush=True);return rows

def score_calibration(root,raw,out,rows):
    import torch,numpy as np,wfdb
    from t04_common import checked_lead_order
    t08,mode=get_pipeline()
    from t07b_common import canonical_digital_hash
    allcal={r['subject_id'] for r in rows if r['split']=='calibration'};alltest={r['subject_id'] for r in rows if r['split']=='test'}
    hashes={r['subject_id']:r for r in read(out/'digital_hash_inventory.csv',HASH_FIELDS)}
    allowed_rows={r['subject_id']:r for r in rows if r['split']=='calibration'}
    work=[dict(r,record_id=r['subject_id']) for r in rows];cal=[r for r in work if r['split']=='calibration'];test=[r for r in work if r['split']=='test']
    final=out/'scores_mimic_calibration.csv';qcfinal=out/'qc_mimic_calibration.csv'
    if final.exists():
        pred=read(final,t08.SCORE_FIELDS);score_check(pred,allcal,alltest);q=read(qcfinal,QC_FIELDS);score_check(q,allcal,alltest);print('T11A_CALIBRATION_RESUME=COMPLETE TEST_OPENED=NO',flush=True);return len(pred)
    model,scaler,logistics=load_models(root)
    def mimic_waveform(r,ds,raw0,allowed,forbidden):
        return calibration_waveform(r,ds,raw0,allowed,forbidden,raw=raw,allcal=allcal,alltest=alltest,allowed_rows=allowed_rows,hashes=hashes,pipeline=t08,wfdb=wfdb,checked_lead_order=checked_lead_order,canonical_digital_hash=canonical_digital_hash)
    chunks=out/'score_parts';chunks.mkdir(exist_ok=True);pred=[];qrows=[];blocksize=2048
    # Reuse the actual frozen T08 inference/QC/model path; only the record locator/reader
    # is adapted to the new PhysioNet dataset. Never change the frozen module on disk.
    old=t08.waveform;t08.waveform=mimic_waveform
    try:
        for start in range(0,len(cal),blocksize):
            block=cal[start:start+blocksize];ids={r['record_id'] for r in block};p=chunks/f'scores_{start:06d}.csv';q=chunks/f'qc_{start:06d}.csv'
            if p.exists() or q.exists():
                check(p.exists() and q.exists(),'INCOMPLETE_SCORE_CHECKPOINT '+str(start));pp=checkpoint_read(p,t08.SCORE_FIELDS);qq=checkpoint_read(q,QC_FIELDS)
            else:
                # Include all forbidden IDs in native T08 partition as well.
                pp,rawqc=t08.infer(root,raw,'MIMIC',block+test,model,'cuda',scaler,logistics)
                check(len(rawqc)==len(block),'QC_COUNT');qq=[dict(record_id=r['record_id'],**v) for r,v in zip(block,rawqc)]
                score_check(pp,ids,alltest);score_check(qq,ids,alltest);checkpoint_write(p,pp,t08.SCORE_FIELDS);checkpoint_write(q,qq,QC_FIELDS)
            score_check(pp,ids,alltest);score_check(qq,ids,alltest);pred.extend(pp);qrows.extend(qq);print(f'T11A_CALIBRATION_PROGRESS={len(pred)}/{len(cal)} TEST_OPENED=NO',flush=True)
    finally:t08.waveform=old
    score_check(pred,allcal,alltest);score_check(qrows,allcal,alltest);write(qcfinal,qrows,QC_FIELDS);write(final,pred,t08.SCORE_FIELDS)
    print(f'T11A_CALIBRATION_SCORE_PASS CAL={len(pred)} TEST_SCORED=0 TEST_OPENED=NO',flush=True);return len(pred)

def finish(root,out,state,total,downloaded,verified_n,rows,scored,start):
    check(hash_map(root)==state['frozen'],'FROZEN_SOURCE_OR_MODEL_CHANGED')
    raw=root.parent/'Shared_Data/raw/MIMIC_IV_ECG_v1.0';check(all(sha(raw/k)==v for k,v in state['metadata'].items()),'FROZEN_METADATA_CHANGED')
    check(sha(root/'outputs/T07b/mimic_earliest_by_subject.csv')==state['earliest_sha256'],'EARLIEST_METADATA_CHANGED')
    locked_rows(out);cal=sum(r['split']=='calibration' for r in rows);test=len(rows)-cal;check(scored==cal,'FINAL_SCORE_COUNT')
    # Include checkpoints and diagnostic failure logs; no raw files in this manifest.
    files=[p for p in sorted(out.rglob('*')) if p.is_file() and p.name not in ('MANIFEST.sha256','.run.lock')];check(all(not p.is_symlink() and not p.name.endswith('.tmp') for p in files),'OUTPUT_INCOMPLETE')
    names={p.relative_to(out).as_posix() for p in files};required={'download_sizes.csv','download_status.csv','input_receipt.json','digital_hash_inventory.csv','duplicate_mimic_members.csv','flow_mimic.csv','split_mimic.csv','split_counts_mimic.csv','p_null_mimic.csv','COHORT_LOCK.json','scores_mimic_calibration.csv','qc_mimic_calibration.csv'};check(required<=names,'DELIVERABLE_MISSING '+str(required-names))
    manifest=''.join(f'{sha(p)}  {p.relative_to(out).as_posix()}\n' for p in files).encode();stable(out/'MANIFEST.sha256',manifest);mh=sha(out/'MANIFEST.sha256')
    report=f'''# EXECUTOR REPORT | NCHU_5090_A03-T11A\n\nSTATUS: T11A_PASS\n\n- Dataset: MIMIC-IV-ECG v1.0, DOI 10.13026/4nqg-sb35, ODbL 1.0.\n- Selected subjects: 161352; selected files: 322704.\n- HTTP HEAD total bytes: {total}; downloaded (new in completed inventory): {downloaded}; verified: {verified_n}.\n- Eligible: {len(rows)}; calibration: {cal}; test: {test}; scored calibration: {scored}; test scored: 0.\n- MACHINE_LABEL; no age rule.\n- Pre-lock digital-only read for readability and canonical duplicate hashing; no physical conversion or inference before split.\n- Exact duplicate comparison uses frozen canonical digital hashes and separately named raw-array-v1 hashes on int16 MIMIC arrays. No cross-format fuzzy matching. Prior cohorts remain unchanged.\n- Pipeline mode: {state['pipeline_audit']['mode']}; T08 inference/QC/model path or verified A6 fallback, dataset-specific waveform locator/reader adapted to WFDB.\n- Test waveform read after lock: NO. Test scoring: NO. H1/H3/P3 analysis: NOT RUN.\n- Input, lock, hash source and checkpoint receipts are included in outputs/T11A. The operational process lock is excluded from the scientific manifest.\n- Manifest SHA-256: {mh}.\n- Frozen inputs unchanged: YES.\n\nT11A_PASS downloaded={downloaded} verified={verified_n} eligible={len(rows)} calibration={cal} test={test} TEST_OPENED=NO\n'''
    stable(root/'reports/NCHU_5090_A03-T11A_REPORT.md',report.encode());print(f'T11A_MANIFEST_SHA256={mh} DELIVERABLE_FILES={len(files)} RUNTIME_S={time.perf_counter()-start:.3f}',flush=True)
    print(f'T11A_PASS downloaded={downloaded} verified={verified_n} eligible={len(rows)} calibration={cal} test={test} TEST_OPENED=NO FROZEN_UNCHANGED=YES',flush=True)

def main(root):
    import yaml
    start=time.perf_counter();root=Path(root).resolve(strict=True);check(root.name=='NCHU_5090_A03','PROJECT_ROOT');out=root/'outputs/T11A';out.mkdir(exist_ok=True)
    with run_lock(out):execute(root,out,start)

def execute(root,out,start):
    import yaml
    check(yaml.safe_load((root/'configs/t11a.yaml').read_text())==EXPECTED_CONFIG,'CONFIG_MISMATCH');raw=(root.parent/'Shared_Data/raw/MIMIC_IV_ECG_v1.0').resolve(strict=True)
    run_tests(root);rows,jobs,digital,raw_array,sources,ambiguous,registry,pipeline_audit=preflight(root,raw)
    state=ensure_state(out,root,raw,rows,jobs,sources,ambiguous,pipeline_audit)
    locked=(out/'split_mimic.csv').exists() or (out/'COHORT_LOCK.json').exists();
    if locked:locked_rows(out)
    # No dataset data transfer before input schemas, frozen manifests, GPU and network probe pass.
    probe=head(jobs[0]);print(f'T11A_NETWORK_PROBE_PASS CONTENT_LENGTH={probe["bytes"]}',flush=True)
    sizes=head_sizes(out,jobs);total,downloaded,verified_n=acquire(out,raw,sizes,locked);register(registry,total)
    if locked:split=locked_rows(out)
    else:split=make_lock(out,rows,digital_inventory(out,raw,rows),digital,raw_array,ambiguous)
    scored=score_calibration(root,raw,out,split);finish(root,out,state,total,downloaded,verified_n,split,scored,start)

class Tee:
    def __init__(self,stream,file):self.stream=stream;self.file=file
    def write(self,s):self.stream.write(s);self.file.write(s);self.flush();return len(s)
    def flush(self):self.stream.flush();self.file.flush()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',required=True);a=p.parse_args();root=Path(a.project_root).resolve(strict=True);check(root.name=='NCHU_5090_A03','PROJECT_ROOT');(root/'logs').mkdir(exist_ok=True)
    log=root/'logs'/f'NCHU_5090_A03-T11A_{stamp()}.log'
    with log.open('x',encoding='utf-8',newline='\n') as f:
        stdout,stderr=sys.stdout,sys.stderr;sys.stdout=Tee(stdout,f);sys.stderr=Tee(stderr,f)
        try:
            print('PROJECT_ID=NCHU_5090_A03 TASK_ID=T11A TEST_OPENED=NO LOG='+str(log),flush=True);main(root)
        except BaseException as e:
            traceback.print_exc();print('T11A_FAIL '+type(e).__name__+': '+str(e)+' TEST_OPENED=NO PARTIAL_OUTPUT_PRESERVED=YES',flush=True);sys.exit(2)
        finally:sys.stdout=stdout;sys.stderr=stderr
