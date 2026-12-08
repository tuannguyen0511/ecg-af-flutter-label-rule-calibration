"""T05 frozen input fingerprints, one-time boundary and deterministic output utilities."""
from __future__ import annotations
import csv,hashlib,io,json,os,re,sys
from pathlib import Path
from datetime import datetime,timezone

PROJECT='NCHU_5090_A03'
EXPECTED_MANIFESTS={
 'T01':'379c46c355daa88efa2a8672ffe9c84eb257e5941975dff023c0c7c009ffe775',
 'T02':'cf2db7a5ec814cf52569fd84e4924473f98d91ceb65de2e243dec48aa75178c4',
 'T03':'e822ef4277bc437b63f180704cb6f05502b8f290d6b3847b83872b2502bc0706',
 'T04':'0df8f107f572e215fc89e52f49865166d1009deb1ba223c19e80bb92ebe87edb'}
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


def sha_bytes(blob):return hashlib.sha256(blob).hexdigest()
def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def utc_now():return datetime.now(timezone.utc).isoformat(timespec='microseconds')

def csv_blob(columns,rows):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore',lineterminator='\n')
    w.writeheader()
    for row in rows:w.writerow({x:row.get(x,'') for x in columns})
    return f.getvalue().encode('utf-8')

def csv_rows(path,cols=()):
    with Path(path).open('r',encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f)
        if not set(cols).issubset(r.fieldnames or []):raise RuntimeError('T05_CSV_SCHEMA_MISSING '+str(path)+' '+str(set(cols)-set(r.fieldnames or [])))
        data=list(r)
    return data

def stable_write(path,content):
    path=Path(path)
    if path.is_symlink():raise RuntimeError('T05_OUTPUT_SYMLINK '+str(path))
    if path.exists():
        if sha_file(path)!=sha_bytes(content):raise RuntimeError('T05_OUTPUT_HASH_CHANGED '+str(path))
        return 'REUSED'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:f.write(content)
    return 'CREATED'

def verify_sha_manifest(path,expected_hash=None,ext=None):
    path=Path(path)
    if not path.is_file() or path.is_symlink():raise RuntimeError('T05_MANIFEST_MISSING '+str(path))
    if expected_hash and sha_file(path)!=expected_hash:raise RuntimeError('T05_MANIFEST_SHA_MISMATCH '+str(path))
    folder=path.parent;items={}
    for line in path.read_text(encoding='ascii').splitlines():
        m=re.fullmatch(r'([0-9a-f]{64})  ([A-Za-z0-9_.-]+)',line)
        if not m:raise RuntimeError('T05_MANIFEST_FORMAT_INVALID '+str(path))
        digest,name=m.groups()
        if name in items or (ext and not name.endswith(ext)):raise RuntimeError('T05_MANIFEST_DUPLICATE_OR_EXT '+name)
        f=folder/name
        if not f.is_file() or f.is_symlink() or sha_file(f)!=digest:raise RuntimeError('T05_MANIFEST_CONTENT_INVALID '+str(f))
        items[name]=digest
    if ext:
        actual={x.name for x in folder.glob('*'+ext)}
        if actual!=set(items):raise RuntimeError('T05_MANIFEST_FILE_SET_DIFFERENT '+str(folder))
    return items

def verify_inputs(project):
    root=Path(project).resolve()
    if root.name.lower()!=PROJECT.lower():raise RuntimeError('T05_PROJECT_MISMATCH')
    for k,h in EXPECTED_MANIFESTS.items():
        d=verify_sha_manifest(root/'outputs'/k/'MANIFEST.sha256',h,ext='.csv')
        print(f'T05_INPUT_MANIFEST_PASS={k} files={len(d)}',flush=True)
    m=verify_sha_manifest(root/'models/T04/MANIFEST.sha256')
    if m!=WEIGHT_HASHES:raise RuntimeError('T05_FROZEN_WEIGHT_MANIFEST_MISMATCH')
    cfg=root/'configs/t04_models.yaml'
    if sha_file(cfg)!=T04_CONFIG_SHA:raise RuntimeError('T05_T04_CONFIG_CHANGED')
    import yaml
    lock=yaml.safe_load(cfg.read_text(encoding='utf-8-sig'))
    if lock.get('threshold_status')!='locked' or any(not isinstance(lock.get(f'm{i}_threshold_logit'),(float,int)) for i in (1,2,3)):
        raise RuntimeError('T05_THRESHOLDS_NOT_LOCKED')
    if lock.get('benchmark_commit')!='cdbf4e66d7e57d9b6a2657b6024716212b8d0afa':
        raise RuntimeError('T05_BENCHMARK_COMMIT_CHANGED')
    a5=root/'plan/AMENDMENT_A5_ANALYSIS_SPEC.md'
    inline=root/'configs/t05_A5_inline_spec.txt'
    if a5.is_file():
        if sha_file(a5)!=A5_SHA:raise RuntimeError('T05_A5_AUTHORITATIVE_SHA_MISMATCH')
        source='AUTHORITATIVE_FILE';source_sha=A5_SHA
    else:
        if not inline.is_file():raise RuntimeError('T05_A5_SPEC_NOT_AVAILABLE')
        s=inline.read_text(encoding='utf-8')
        for required in ['Bootstrap','P_model','P_null','label budgets','## 7. Outputs']:
            if required.lower() not in s.lower():raise RuntimeError('T05_A5_INLINE_INCOMPLETE '+required)
        source='INLINE_MESSAGE';source_sha=sha_file(inline)
    analysis_cfg=root/'configs/t05_analysis.yaml'
    fixed=yaml.safe_load(analysis_cfg.read_text(encoding='utf-8'))
    conditions=[fixed.get('bootstrap_replicates')==2000,fixed.get('bootstrap_seed')==20261120,
       fixed.get('label_budgets')==[50,100,200,500],fixed.get('label_budget_repeats')==200,
       fixed.get('label_budget_seed')==20261121,fixed.get('test_n_expected')==4895]
    if not all(conditions):raise RuntimeError('T05_A5_CONFIG_FROZEN_FIELDS_INCONSISTENT')
    print(f'T05_A5_SOURCE={source} A5_SHA256={source_sha}',flush=True)
    return root,lock,source,source_sha

def test_id_list(root):
    path=root/'outputs/T04/a4_split_manifest.csv'; ids=[];cal=[]
    # Before freeze, only the split and ID fields are accessed, as required to hash A4 test ID list.
    with path.open(encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f)
        if not {'record_id','set_type','split_a4'}.issubset(r.fieldnames or []):raise RuntimeError('T05_A4_SPLIT_FIELDS_MISSING')
        for item in r:
            if item['set_type']!='a4_primary':continue
            if item['split_a4']=='test':ids.append(item['record_id'])
            elif item['split_a4']=='calibration':cal.append(item['record_id'])
            else:raise RuntimeError('T05_BAD_PRIMARY_SPLIT')
    if len(ids)!=4895 or len(cal)!=4895 or len(set(ids))!=4895 or set(ids)&set(cal):
        raise RuntimeError('T05_TEST_ID_LIST_INVALID')
    return sorted(ids),sorted(cal)

def source_inventory(root):
    paths=sorted((root/'src').glob('t05_*.py'))+sorted((root/'tests').glob('test_t05_*.py'))
    paths+=sorted((root/'configs').glob('t05_*'))
    if not paths or not any(x.name=='t05_analysis.yaml' for x in paths):raise RuntimeError('T05_CODE_NOT_INSTALLED')
    return {x.relative_to(root).as_posix():sha_file(x) for x in paths}

def freeze_receipt_payload(root,source,source_sha,ids):
    vals={'PROJECT_ID':PROJECT,'TASK_ID':'T05','A5_SOURCE':source,'A5_SOURCE_SHA256':source_sha,
          'A4_TEST_ID_COUNT':str(len(ids)),
          'A4_TEST_ID_LIST_SHA256':sha_bytes(('\n'.join(ids)+'\n').encode('utf-8')),
          'T04_MODELS_MANIFEST_SHA256':sha_file(root/'models/T04/MANIFEST.sha256'),
          'T04_MODELS_CONFIG_SHA256':sha_file(root/'configs/t04_models.yaml')}
    for k,v in source_inventory(root).items():vals['FILE_SHA256_'+k]=v
    for k,v in sorted(WEIGHT_HASHES.items()):vals['MODEL_SHA256_'+k]=v
    return vals

def parse_kv(path):
    d={}
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if '=' in line:
            k,v=line.split('=',1)
            if k in d:raise RuntimeError('T05_RECEIPT_DUPLICATE_KEY')
            d[k]=v
    return d

def ensure_receipt(root,source,source_sha,ids,create=False):
    receipt=root/'outputs/T05/FREEZE_RECEIPT.txt';expected=freeze_receipt_payload(root,source,source_sha,ids)
    if receipt.exists():
        old=parse_kv(receipt)
        for k,v in expected.items():
            if old.get(k)!=v:raise RuntimeError('T05_FROZEN_HASH_CHANGED '+k)
        if not old.get('FREEZE_TIMESTAMP_UTC'):raise RuntimeError('T05_RECEIPT_TIMESTAMP_MISSING')
        print('T05_FREEZE_RECEIPT_VERIFIED_SHA256='+sha_file(receipt),flush=True)
        return receipt
    if not create:raise RuntimeError('T05_FREEZE_RECEIPT_ABSENT')
    expected['FREEZE_TIMESTAMP_UTC']=utc_now()
    text=''.join(f'{k}={expected[k]}\n' for k in sorted(expected))
    stable_write(receipt,text.encode('utf-8'))
    print('T05_FREEZE_RECEIPT_WRITTEN timestamp='+expected['FREEZE_TIMESTAMP_UTC']+' sha256='+sha_file(receipt),flush=True)
    return receipt

def verify_score_partition(root):
    rows=csv_rows(root/'outputs/T04/a4_split_manifest.csv',('record_id','set_type','split_a4','af_rule_AF','af_rule_AFAFL','sex'))
    d={x['record_id']:x for x in rows}
    if len(d)!=len(rows):raise RuntimeError('T05_A4_DUPLICATE_IDS')
    cal={k:v for k,v in d.items() if v['set_type']=='a4_primary' and v['split_a4']=='calibration'}
    test={k:v for k,v in d.items() if v['set_type']=='a4_primary' and v['split_a4']=='test'}
    if len(cal)!=4895 or len(test)!=4895 or set(cal)&set(test):raise RuntimeError('T05_A4_PARTITION_NOT_EXPECTED')
    return cal,test

def finalize_manifest(root,verify_only=False):
    out=root/'outputs/T05';blobs={}
    names=[]
    for p in sorted(out.iterdir()):
        if p.name=='MANIFEST.sha256':continue
        if p.is_symlink() or not p.is_file():raise RuntimeError('T05_UNEXPECTED_OUTPUT_OBJECT '+p.name)
        if p.suffix not in ('.csv','.txt','.png','.flag'):raise RuntimeError('T05_UNEXPECTED_OUTPUT_EXTENSION '+p.name)
        names.append(p.name);blobs[p.name]=sha_file(p)
    required={'FREEZE_RECEIPT.txt','TEST_OPENED.flag','scores_lsas_test.csv',
       'primary_endpoint.csv','bootstrap_replicates_m3.csv','secondary_models_endpoint.csv',
       'between_model_brier.csv','cell_metrics.csv','intercept_only_variant.csv','source_only.csv',
       'label_budget.csv','v1_consistency.csv','sex_subgroups_exploratory.csv'}
    for i in range(1,5):required|={f'calibration_plot_m3_C{i}.csv',f'calibration_plot_m3_C{i}.png'}
    if set(names)!=required:raise RuntimeError('T05_DELIVERABLE_FILE_SET_INCOMPLETE missing='+str(sorted(required-set(names)))+' extra='+str(sorted(set(names)-required)))
    manifest=''.join(f'{blobs[k]}  {k}\n' for k in sorted(blobs)).encode('ascii')
    status=stable_write(out/'MANIFEST.sha256',manifest)
    if sha_file(out/'MANIFEST.sha256')!=sha_bytes(manifest):raise RuntimeError('T05_MANIFEST_VERIFICATION_FAIL')
    print('T05_MANIFEST_VERIFY_PASS sha256='+sha_bytes(manifest)+' files='+str(len(blobs))+' status='+status,flush=True)
    return sha_bytes(manifest)
