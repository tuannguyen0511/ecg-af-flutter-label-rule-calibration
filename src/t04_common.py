"""NCHU_5090_A03-T04 read-only input provenance, deterministic CSV, safety gates."""
from __future__ import annotations
import csv, hashlib, io, json, os, re, sys, time
from pathlib import Path
from collections import Counter, defaultdict

PROJECT='NCHU_5090_A03'; TASK='T04'
MANIFESTS={'T01':'379c46c355daa88efa2a8672ffe9c84eb257e5941975dff023c0c7c009ffe775',
           'T02':'cf2db7a5ec814cf52569fd84e4924473f98d91ceb65de2e243dec48aa75178c4',
           'T03':'e822ef4277bc437b63f180704cb6f05502b8f290d6b3847b83872b2502bc0706'}
SEED='A03-G1-split-v2'; GIT_COMMIT='cdbf4e66d7e57d9b6a2657b6024716212b8d0afa'
LEADS=('I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6')
CATEGORIES=('AF_only','AFL_only','AF_and_AFL','neither','unreadable')
PFORM='P_null=[pi_ALL*(1-pi_AF)^2+(1-pi_ALL)*pi_AF^2]-pi_ALL*(1-pi_ALL)'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def sha_raw(data):return hashlib.sha256(data).hexdigest()

def read_csv(path,required=()):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f)
        missing=set(required)-set(r.fieldnames or [])
        if missing:raise RuntimeError('INPUT_SCHEMA_ERROR '+str(path)+' '+str(sorted(missing)))
        return list(r)

def csv_bytes(columns,rows):
    f=io.StringIO(newline='');w=csv.DictWriter(f,fieldnames=list(columns),extrasaction='ignore',lineterminator='\n')
    w.writeheader()
    for row in rows:w.writerow({x:row.get(x,'') for x in columns})
    return f.getvalue().encode('utf-8')

def safe_write(path,data,allow_existing=True):
    path=Path(path)
    if path.is_symlink():raise RuntimeError('SYMLINK_BLOCKED '+str(path))
    if path.exists():
        if not allow_existing or sha(path)!=sha_raw(data):raise RuntimeError('OUTPUT_CONFLICT_NO_OVERWRITE '+str(path))
        return 'REUSED'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:f.write(data)
    return 'CREATED'

def verify_manifest(folder, expected, required=()):
    folder=Path(folder)
    m=folder/'MANIFEST.sha256'
    if not m.is_file() or m.is_symlink() or sha(m)!=expected:
        raise RuntimeError('INPUT_MANIFEST_SHA256_FAIL '+str(m))
    found={}
    for line in m.read_text(encoding='ascii').splitlines():
        mat=re.fullmatch(r'([0-9a-f]{64})  ([A-Za-z0-9_.-]+\.csv)',line)
        if not mat:raise RuntimeError('MANIFEST_INVALID_ENTRY '+line[:100])
        h,n=mat.groups()
        if n in found:raise RuntimeError('MANIFEST_DUPLICATE '+n)
        p=folder/n
        if not p.is_file() or p.is_symlink() or sha(p)!=h:raise RuntimeError('MANIFEST_FILE_HASH_FAIL '+str(p))
        found[n]=h
    if set(required)-found.keys():raise RuntimeError('MANIFEST_REQUIRED_MISSING '+str(set(required)-found.keys()))
    if set(x.name for x in folder.glob('*.csv')) != set(found):raise RuntimeError('MANIFEST_EXTRA_OR_MISSING_CSV')
    return len(found)

def current_project(root,strict_protocol=True):
    root=Path(root).resolve()
    if root.name.lower()!=PROJECT.lower():raise RuntimeError('PROJECT_CONTEXT_MISMATCH=BLOCKED')
    state=root/'PROJECT_STATE.md'
    if state.is_file():
        t=state.read_text(encoding='utf-8-sig',errors='replace')
        for tag in re.findall(r'(?im)^\s*(?:project_id|project\s*id)\s*[:=]\s*[`"\']?([\w-]+)',t):
            if tag.upper()!=PROJECT:raise RuntimeError('PROJECT_CONTEXT_MISMATCH=BLOCKED project_state')
        # T03 -> T04 is explicitly authorized by T04 Director order; stale state is recorded, never changed.
    order=root/'plan/orders/NCHU_5090_A03-T04_ORDER.md'
    if order.is_file() and 'NCHU_5090_A03-T04' not in order.read_text(encoding='utf-8-sig',errors='replace'):
        raise RuntimeError('DIRECTOR_T04_ORDER_CONTEXT_MISMATCH')
    plan=root/'plan/03_Ke_hoach_ECG_12_chuyen_dao.md'
    if not plan.is_file():raise RuntimeError('PROTOCOL_MAIN_NOT_FOUND')
    refs=[]; texts=[]
    for p in sorted((root/'plan').rglob('*.md')):
        if p.is_symlink():raise RuntimeError('PROTOCOL_SYMLINK_BLOCKED')
        refs.append((p.relative_to(root).as_posix(),sha(p)))
        texts.append(p.name+'\n'+p.read_text(encoding='utf-8-sig',errors='replace'))
    joined='\n'.join(texts)
    if strict_protocol:
        missing=[x for x in ('A1','A2','A3','A4') if not re.search(r'(?i)\b(?:amendment[ _-]*)?'+x+r'\b',joined)]
        if missing:raise RuntimeError('AMENDMENTS_NOT_FOUND_IN_PLAN='+','.join(missing))
    counts={}
    for key,h in MANIFESTS.items():
        required={'T01':('ptbxl_labels.csv',),'T02':('lsas_labels_v2.csv',),'T03':('lsas_split_manifest.csv','ptbxl_labels.csv')}.get(key,())
        counts[key]=verify_manifest(root/f'outputs/{key}',h,required)
    cfg=root/'configs/t01_paths.yaml'
    if not cfg.is_file():raise RuntimeError('T01_PATHS_MISSING')
    values={}
    for line in cfg.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip() or line.lstrip().startswith('#'):continue
        k,sep,v=line.partition(':')
        if not sep:raise RuntimeError('T01_CONFIG_MALFORMED')
        values[k.strip()]=v.strip().strip('"\'')
    if values.get('project_dir')!=PROJECT:raise RuntimeError('T01_CONFIG_CONTEXT_MISMATCH')
    raw={}
    for tag in ('ptb_raw','lsas_raw'):
        rel=values.get(tag,'').replace('\\','/')
        if not rel or rel.startswith('/') or ':' in rel or '..' in Path(rel).parts:raise RuntimeError('UNSAFE_RAW_PATH '+tag)
        p=(root.parent/rel).resolve()
        if not p.is_relative_to(root.parent.resolve()) or not p.is_dir():raise RuntimeError('RAW_DIR_MISSING '+tag)
        raw[tag]=p
    print('T04_INPUT_PREFLIGHT_PASS manifest_counts='+json.dumps(counts,sort_keys=True),flush=True)
    print('T04_PROTOCOL_HASHES='+json.dumps(refs,ensure_ascii=False),flush=True)
    return root,raw,refs

def manifest_output(folder,blobs,fresh=False):
    folder=Path(folder)
    if not fresh:folder.mkdir(parents=True,exist_ok=True)
    for name,blob in sorted(blobs.items()):
        if not re.fullmatch(r'[a-z0-9_]+\.csv',name):raise RuntimeError('BAD_OUTPUT_NAME')
        if fresh and not (folder/name).is_file():raise RuntimeError('FRESH_OUTPUT_MISSING '+name)
        print('T04_OUTPUT_'+safe_write(folder/name,blob)+'='+name,flush=True)
    m=''.join(f'{sha_raw(blobs[k])}  {k}\n' for k in sorted(blobs)).encode('ascii')
    if fresh and not (folder/'MANIFEST.sha256').is_file():raise RuntimeError('FRESH_MANIFEST_MISSING')
    safe_write(folder/'MANIFEST.sha256',m)
    if not fresh:
        unexpected=set(x.name for x in folder.glob('*.csv'))-set(blobs)
        if unexpected:raise RuntimeError('OUTPUT_UNLISTED_CSV '+str(unexpected))
    v=verify_manifest(folder,sha_raw(m),blobs)
    print('T04_OUTPUT_MANIFEST_VERIFY_PASS files='+str(v)+' sha256='+sha_raw(m),flush=True)
    return sha_raw(m)

def peak_mb():
    try:
        import psutil
        return psutil.Process().memory_info().peak_wset/1e6 if os.name=='nt' else __import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss/1024
    except Exception:return None

def split_hash(rid):return hashlib.sha256((SEED+str(rid)).encode()).hexdigest()

def pnull(rows):
    if not rows:raise RuntimeError('EMPTY_PNULL_SUBSET')
    n=len(rows);af=sum(int(r['af_rule_AF']) for r in rows);all_=sum(int(r['af_rule_AFAFL']) for r in rows)
    pi_af=af/n;pi_all=all_/n
    score=pi_all*(1-pi_af)**2+(1-pi_all)*pi_af**2-pi_all*(1-pi_all)
    return dict(N=n,n_AF=af,n_AFAFL=all_,pi_AF=f'{pi_af:.12f}',pi_ALL=f'{pi_all:.12f}',**{PFORM:f'{score:.12f}'})

def checked_lead_order(names):
    if len(names)!=12 or len(set(s.casefold() for s in names))!=12 or set(s.casefold() for s in names)!=set(s.casefold() for s in LEADS):
        raise RuntimeError('LEADS_NOT_PTBL_12='+str(names))
    return [next(i for i,s in enumerate(names) if s.casefold()==required.casefold()) for required in LEADS]
