"""NCHU_5090_A03-T06: immutable input validation and byte-stable writers."""
from __future__ import annotations
import csv, hashlib, io, re, json, os, sys, time
from pathlib import Path

PROJECT='NCHU_5090_A03'
EXPECTED={
 'T02':'cf2db7a5ec814cf52569fd84e4924473f98d91ceb65de2e243dec48aa75178c4',
 'T03':'e822ef4277bc437b63f180704cb6f05502b8f290d6b3847b83872b2502bc0706',
 'T04':'0df8f107f572e215fc89e52f49865166d1009deb1ba223c19e80bb92ebe87edb',
 'T05':'98e5b05fa003c45059b50ef0408674e7993605110bcb543f9002ead49a727d86'}
T04_CONFIG_SHA='62393365746d4ea4af7d9e124eb296ca880791d1fcd3b8acf2704daf24f4a99b'
A5_SHA='7834b6e7baf57bd52169b27d46239e6a89026649358abcc53681a8a840baa95b'
WEIGHT_HASHES={
 'fold18_scaler.json':'4b07720c45cddd61b834a9fee097046efd0dcacfb2c81d3f43bf7df151461467',
 'm1.json':'67f4a1047276bb655671c6d46638cdfec522bcf2ce0c38a6126e18c02ebd18b3',
 'm2.json':'698d2b647f64249a2a4f25696180c9b58adf337565d463f14d4edd5f979fd359',
 'm3.json':'25b7eac4ca932d9404c3aeb1317513d98d37957e5c91d0b5ace6fdd072397fa3',
 'm3.pt':'e14d9a4de27f4a6dd0951e3e775af37e78274368142a9ca5a41cc8e52538cb73',
 'm3_candidate_lr_0p0003.pt':'613b8bef7283290e202d284f4ac686df40216a00c449eab648f15923cd6e4cd2',
 'm3_candidate_lr_0p001.pt':'e14d9a4de27f4a6dd0951e3e775af37e78274368142a9ca5a41cc8e52538cb73',
 'm3_probe.json':'b2eb5936b883fb8d79bf7e515cdfdef046dcedd69629b160b41498fd421f0056'}

def sha_blob(blob):return hashlib.sha256(blob).hexdigest()
def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def csv_bytes(columns, rows):
    f=io.StringIO(newline='');w=csv.DictWriter(f,fieldnames=list(columns),extrasaction='raise',lineterminator='\n')
    w.writeheader()
    for row in rows:
        x={c:row.get(c,'') for c in columns};w.writerow(x)
    return f.getvalue().encode('utf-8')

def read_csv(path,required=()):
    path=Path(path)
    if path.is_symlink() or not path.is_file():raise RuntimeError('T06_SOURCE_MISSING_OR_SYMLINK '+str(path))
    with path.open(encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f);columns=r.fieldnames or []
        if len(set(columns))!=len(columns):raise RuntimeError('T06_DUPLICATE_CSV_HEADER '+str(path))
        missing=set(required)-set(columns)
        if missing:raise RuntimeError('T06_REQUIRED_CSV_COLUMNS_MISSING '+str(path)+' '+str(sorted(missing)))
        return columns,list(r)

def verify_manifest(path,expected=None):
    path=Path(path)
    if path.is_symlink() or not path.is_file() or (expected and sha_file(path)!=expected):
        raise RuntimeError('T06_MANIFEST_SHA_MISMATCH '+str(path))
    files={}
    for line in path.read_text(encoding='ascii').splitlines():
        m=re.fullmatch(r'([0-9a-f]{64})  ([A-Za-z0-9_.-]+)',line)
        if not m:raise RuntimeError('T06_MANIFEST_INVALID_ENTRY '+str(path))
        h,name=m.groups();p=path.parent/name
        if name in files or not p.is_file() or p.is_symlink() or sha_file(p)!=h:
            raise RuntimeError('T06_MANIFEST_FILE_MISMATCH '+str(p))
        files[name]=h
    actual={x.name for x in path.parent.iterdir() if x.is_file() and x.name!='MANIFEST.sha256'}
    # T03 uses a checkpoint alongside the manifest; allowed unlisted artifacts are not consumed.
    if path.parent.name!='T03' and actual!=set(files):
        raise RuntimeError('T06_MANIFEST_FILESET_MISMATCH '+str(path))
    return files

def verify_project_state(path):
    """Validate explicit project ID fields without a backtracking lookahead.

    PROJECT_STATE.md may be ordinary Markdown. Only standalone PROJECT_ID
    assignments are interpreted, as in the original preflight; other project
    notes are not grounds for guessing an identity. A conflicting assignment
    always blocks execution.
    """
    path=Path(path)
    if not path.is_file():
        return
    state=path.read_text(encoding='utf-8-sig',errors='replace')
    for line in state.splitlines():
        m=re.match(r'^[ \t]*PROJECT_ID[ \t]*[:=][ \t]*(.*)$', line, flags=re.I)
        if m is not None:
            value=m.group(1).strip()
            if value.casefold()!=PROJECT.casefold():
                raise RuntimeError('T06_PROJECT_STATE_MISMATCH')

def verify_inputs(root):
    root=Path(root).resolve()
    if root.name.lower()!=PROJECT.lower():
        raise RuntimeError('T06_PROJECT_CONTEXT_MISMATCH')
    verify_project_state(root/'PROJECT_STATE.md')
    details={}
    for step,digest in EXPECTED.items():
        entries=verify_manifest(root/'outputs'/step/'MANIFEST.sha256',digest)
        details[step]={'files':len(entries),'sha256':digest}
        print('T06_INPUT_MANIFEST_PASS='+step+' files='+str(len(entries)),flush=True)
    weight=verify_manifest(root/'models/T04/MANIFEST.sha256')
    if weight!=WEIGHT_HASHES:raise RuntimeError('T06_T04_MODEL_WEIGHTS_CHANGED')
    if sha_file(root/'configs/t04_models.yaml')!=T04_CONFIG_SHA:
        raise RuntimeError('T06_T04_CONFIG_SHA_MISMATCH')
    a5=root/'plan/AMENDMENT_A5_ANALYSIS_SPEC.md'
    if not a5.is_file() or sha_file(a5)!=A5_SHA:raise RuntimeError('T06_A5_SPEC_HASH_MISMATCH')
    main=root/'plan/03_Ke_hoach_ECG_12_chuyen_dao.md'
    if not main.is_file() or 'A4' not in main.read_text(encoding='utf-8-sig'):
        raise RuntimeError('T06_A4_AUDIT_PLAN_NOT_FOUND')
    import yaml
    lock=yaml.safe_load((root/'configs/t04_models.yaml').read_text(encoding='utf-8'))
    if lock.get('threshold_status')!='locked':raise RuntimeError('T06_THRESHOLDS_NOT_LOCKED')
    thresholds={}
    for model in ('M1','M2','M3'):
        value=float(lock[model.lower()+'_threshold_logit'])
        if not __import__('math').isfinite(value):raise RuntimeError('T06_NONFINITE_THRESHOLD')
        thresholds[model]=value
    details['model_manifest_sha256']=sha_file(root/'models/T04/MANIFEST.sha256')
    details['A5_sha256']=A5_SHA
    print('T06_INPUT_MODEL_MANIFEST_PASS files='+str(len(weight)),flush=True)
    print('T06_TEST_WAVEFORM_READS=0 T05_REANALYSIS=NO',flush=True)
    return root,thresholds,details

def safe_write(path,blob,verify_only=False):
    p=Path(path)
    if p.is_symlink():raise RuntimeError('T06_OUTPUT_SYMLINK '+str(p))
    digest=sha_blob(blob)
    if p.exists():
        if not p.is_file() or sha_file(p)!=digest:raise RuntimeError('T06_OUTPUT_CONFLICT '+str(p))
        return 'REUSED'
    if verify_only:raise RuntimeError('T06_FRESH_MISSING_OUTPUT '+str(p))
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:f.write(blob)
    return 'CREATED'

def finalize(root,blobs,verify_only=False):
    out=root/'outputs/T06'
    for name,blob in sorted(blobs.items()):
        if not re.fullmatch(r'[A-Za-z0-9_.-]+\.(csv|png|tex)',name):raise RuntimeError('T06_UNSAFE_NAME '+name)
        status=safe_write(out/name,blob,verify_only=verify_only)
        print('T06_OUTPUT_'+status+'='+name+' sha256='+sha_blob(blob),flush=True)
    listing=''.join(f'{sha_blob(blobs[k])}  {k}\n' for k in sorted(blobs)).encode('ascii')
    safe_write(out/'MANIFEST.sha256',listing,verify_only=verify_only)
    observed={p.name for p in out.iterdir() if p.is_file() and p.name!='MANIFEST.sha256'}
    if observed!=set(blobs):raise RuntimeError('T06_OUTPUT_FILE_SET_MISMATCH')
    items=verify_manifest(out/'MANIFEST.sha256',sha_blob(listing))
    if items!={k:sha_blob(v) for k,v in blobs.items()}:raise RuntimeError('T06_MANIFEST_CONTENT_MISMATCH')
    print('T06_MANIFEST_VERIFY_PASS sha256='+sha_blob(listing)+' files='+str(len(items)),flush=True)
    return sha_blob(listing)
