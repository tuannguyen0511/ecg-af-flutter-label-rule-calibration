"""T09 shared read-only input gates and write-once/reproducible output utilities."""
from __future__ import annotations
import csv, hashlib, io, json, os, re, sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT = 'NCHU_5090_A03'
T08_MANIFEST_SHA256 = 'e487cbd3616b2b5c5892bfb6481790cd817986780355cb4470dd3d429f763a97'
COHORTS = ('SPH', 'GEORGIA')
T09_FILES = ('t09_common.py','t09_preflight.py','t09_freeze.py','t09_score_test.py','t09_analyze.py','t09_pool.py','t09_finalize.py')

def require(condition, message):
    if not condition: raise RuntimeError('T09_'+message)

def root_path(project):
    p = Path(project).resolve(strict=True)
    require(p.is_dir() and p.name == PROJECT,'PROJECT_ROOT_MISMATCH')
    return p

def sha(data): return hashlib.sha256(data).hexdigest()
def sha_file(p):
    p = Path(p)
    require(p.is_file() and not p.is_symlink(),'FILE_UNAVAILABLE_OR_SYMLINK '+str(p))
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):h.update(chunk)
    return h.hexdigest()

def utcnow(): return datetime.now(timezone.utc).isoformat(timespec='microseconds')
def utc(t):return datetime.fromisoformat(t.strip().replace('Z','+00:00')).astimezone(timezone.utc)

def read_csv(p, required=()):
    p=Path(p)
    require(p.is_file() and not p.is_symlink(),'CSV_UNAVAILABLE_OR_SYMLINK '+str(p))
    with p.open('r',encoding='utf-8-sig',newline='') as f:
        rd=csv.DictReader(f)
        require(rd.fieldnames and set(required)<=set(rd.fieldnames),'CSV_SCHEMA '+str(p)+' required='+str(required))
        rows=list(rd)
    return rows

def csv_bytes(fields,rows):
    b=io.StringIO(newline='');w=csv.DictWriter(b,fieldnames=fields,lineterminator='\n',extrasaction='ignore')
    w.writeheader();w.writerows(rows)
    return b.getvalue().encode('utf-8')

def stable_write(p,data,verify_only=False):
    p=Path(p);require(not p.is_symlink(),'OUTPUT_SYMLINK '+str(p))
    if p.exists():
        require(p.is_file() and p.read_bytes()==data,'OUTPUT_MISMATCH '+str(p))
        return 'IDENTICAL'
    require(not verify_only,'VERIFY_OUTPUT_MISSING '+str(p))
    p.parent.mkdir(parents=True,exist_ok=True)
    fd=os.open(str(p),os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o644)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(data);f.flush();os.fsync(f.fileno())
    except BaseException:
        try:p.unlink()
        except OSError:pass
        raise
    return 'CREATED'

def unique_map(rows, key='record_id'):
    d={r[key]:r for r in rows}
    require(len(d)==len(rows) and '' not in d,'DUPLICATE_OR_EMPTY_ID')
    return d

def verify_manifest(directory, expected_hash=None):
    p=Path(directory)/'MANIFEST.sha256'
    actual=sha_file(p)
    if expected_hash: require(actual==expected_hash,'FROZEN_MANIFEST_HASH '+str(directory)+' got='+actual)
    lines=p.read_text(encoding='utf-8').splitlines();require(bool(lines),'EMPTY_MANIFEST '+str(p))
    names=set()
    for line in lines:
        match=re.fullmatch(r'([0-9a-f]{64})  ([^\\\r\n]+)',line)
        require(match is not None,'MALFORMED_MANIFEST '+str(p))
        digest,name=match.groups()
        path=Path(name);require(not path.is_absolute() and '..' not in path.parts and name not in names,'UNSAFE_MANIFEST_NAME')
        names.add(name)
        require(sha_file(Path(directory)/path)==digest,'MANIFEST_CONTENT_MISMATCH '+name)
    return actual

def load_splits(root,cohort):
    tag=cohort.lower();rows=read_csv(root/'outputs/T08'/f'split_{tag}.csv',('record_id','split','category','y_AF','y_ALL','afl','sex'))
    ids=unique_map(rows);require(set(r['split'] for r in rows)=={'calibration','test'},'SPLIT_PARTITIONS '+tag)
    require(all(r['category'] in ('AF_only','AFL_only','both','neither') for r in rows),'CATEGORIES '+tag)
    for r in rows:
        a=int(r['y_AF']);b=int(r['y_ALL']);c=int(r['afl'])
        require(a in (0,1) and b in (0,1) and c in (0,1) and b==int(bool(a or c)),'LABEL_IDENTITY '+tag)
        require(r['category']==('both' if a and c else 'AF_only' if a else 'AFL_only' if c else 'neither'),'CATEGORY_IDENTITY '+tag)
    subsets={s:{r['record_id']:r for r in rows if r['split']==s} for s in ('calibration','test')}
    require(not(set(subsets['calibration'])&set(subsets['test'])),'SPLIT_OVERLAP '+tag)
    return subsets

def verify_preflight(root, require_t09=False):
    root=root_path(root)
    require(sha_file(root/'outputs/T08/MANIFEST.sha256')==T08_MANIFEST_SHA256,'T08_MANIFEST_SHA256_MISMATCH')
    verify_manifest(root/'outputs/T08',T08_MANIFEST_SHA256)
    verify_manifest(root/'outputs/T05')
    # Exact T05/T08 imported dependencies and frozen weights exist, no modifications.
    required=['src/t05_statistics.py','src/t05_analyze.py','src/t05_common.py','src/t05_plot.py',
      'src/t08_extension.py','configs/t04_models.yaml','configs/t08_extension.yaml',
      'models/T04/m1.json','models/T04/m2.json','models/T04/m3.pt','models/T04/fold18_scaler.json',
      'plan/AMENDMENT_A5_ANALYSIS_SPEC.md','plan/AMENDMENT_A6_EXTENSION_SPEC.md',
      'outputs/T05/primary_endpoint.csv','outputs/T05/bootstrap_replicates_m3.csv']
    for rel in required:sha_file(root/rel)
    for cohort in COHORTS:
        load_splits(root,cohort)
        rows=read_csv(root/'outputs/T08'/f'scores_{cohort.lower()}_calibration.csv',('record_id','M3_AF_logit'))
        cal=load_splits(root,cohort)['calibration']
        require(set(unique_map(rows))==set(cal),'CALIBRATION_SCORE_IDS '+cohort)
    if require_t09:
        for name in T09_FILES:sha_file(root/'src'/name)
        sha_file(root/'configs/t09_analysis.yaml')
    return root

def score_fields():
    return ['record_id','batch_1','category_v2','M1_AF_logit','M1_AF_probability','M2_AF_logit',
            'M2_AF_probability','M3_AF_logit','M3_AF_probability','M3_AFLT_logit','M3_AFLT_probability']

def checksum_inputs(root):
    files=['plan/AMENDMENT_A5_ANALYSIS_SPEC.md','plan/AMENDMENT_A6_EXTENSION_SPEC.md',
           'configs/t04_models.yaml','configs/t08_extension.yaml','configs/t09_analysis.yaml',
           'src/t05_common.py','src/t05_statistics.py','src/t05_analyze.py','src/t05_plot.py','src/t08_extension.py',
           'models/T04/m1.json','models/T04/m2.json','models/T04/m3.pt','models/T04/fold18_scaler.json',
           'outputs/T05/MANIFEST.sha256','outputs/T08/MANIFEST.sha256',
           'outputs/T08/split_sph.csv','outputs/T08/split_georgia.csv',
           'outputs/T08/scores_sph_calibration.csv','outputs/T08/scores_georgia_calibration.csv']
    files += ['src/'+x for x in T09_FILES]
    # Capture *all* earlier source, test, config and protocol bytes, not just
    # the directly imported files. Exclude only ephemeral interpreter/test cache.
    for dirname in ('src','tests','configs','plan'):
        for p in (root/dirname).rglob('*'):
            if (p.is_file() and not any(q in ('__pycache__','.pytest_cache','.git') for q in p.parts)
                    and not p.name.endswith(('.pyc','.pyo'))):
                files.append(p.relative_to(root).as_posix())
    return {rel:sha_file(root/rel) for rel in sorted(set(files))}

def receipt(root):
    p=root/'outputs/T09/FREEZE_RECEIPT.txt'
    require(p.is_file(),'FREEZE_RECEIPT_MISSING')
    data=json.loads(p.read_text(encoding='utf-8'))
    require(data.get('project_id')==PROJECT and data.get('step')=='T09','FREEZE_CONTEXT')
    require(data.get('hashes')==checksum_inputs(root),'FREEZE_HASH_DRIFT')
    require(data.get('t08_manifest_sha256')==T08_MANIFEST_SHA256,'FREEZE_T08_MANIFEST')
    for co in COHORTS:
        ids='\n'.join(sorted(load_splits(root,co)['test']))+'\n'
        require(data['test_id_sha256'][co]==sha(ids.encode()),'FREEZE_TEST_IDS_CHANGED '+co)
    return data

def write_manifest(root,verify_only=False):
    out=root/'outputs/T09'; excluded={'MANIFEST.sha256'}
    names=sorted(p.name for p in out.iterdir() if p.is_file() and p.name not in excluded)
    require(names,'EMPTY_T09_OUTPUTS')
    data=''.join(f'{sha_file(out/name)}  {name}\n' for name in names).encode()
    stable_write(out/'MANIFEST.sha256',data,verify_only)
    verify_manifest(out,sha(data))
    return sha(data)
