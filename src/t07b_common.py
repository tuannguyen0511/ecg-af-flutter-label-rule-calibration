"""T07b standalone, read-only frozen-input and deterministic artifact utilities."""
from __future__ import annotations
import csv, hashlib, io, json, re
from pathlib import Path

PROJECT='NCHU_5090_A03'
T07_MANIFEST_SHA='411232628e8ef83afe9cfa51fd769822b4e4db683146c21c4f6efc323ce79d66'
OLD_MANIFESTS={
'T01':'379c46c355daa88efa2a8672ffe9c84eb257e5941975dff023c0c7c009ffe775',
'T02':'cf2db7a5ec814cf52569fd84e4924473f98d91ceb65de2e243dec48aa75178c4',
'T03':'e822ef4277bc437b63f180704cb6f05502b8f290d6b3847b83872b2502bc0706',
'T04':'0df8f107f572e215fc89e52f49865166d1009deb1ba223c19e80bb92ebe87edb',
'T05':'98e5b05fa003c45059b50ef0408674e7993605110bcb543f9002ead49a727d86',
'T07':T07_MANIFEST_SHA}
EXPECTED_MODEL_T04={
 'fold18_scaler.json':'4b07720c45cddd61b834a9fee097046efd0dcacfb2c81d3f43bf7df151461467',
 'm1.json':'67f4a1047276bb655671c6d46638cdfec522bcf2ce0c38a6126e18c02ebd18b3',
 'm2.json':'698d2b647f64249a2a4f25696180c9b58adf337565d463f14d4edd5f979fd359',
 'm3.json':'25b7eac4ca932d9404c3aeb1317513d98d37957e5c91d0b5ace6fdd072397fa3',
 'm3.pt':'e14d9a4de27f4a6dd0951e3e775af37e78274368142a9ca5a41cc8e52538cb73',
 'm3_candidate_lr_0p0003.pt':'613b8bef7283290e202d284f4ac686df40216a00c449eab648f15923cd6e4cd2',
 'm3_candidate_lr_0p001.pt':'e14d9a4de27f4a6dd0951e3e775af37e78274368142a9ca5a41cc8e52538cb73',
 'm3_probe.json':'b2eb5936b883fb8d79bf7e515cdfdef046dcedd69629b160b41498fd421f0056'}
LEADS=('I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6')

def sha_file(fp):
 h=hashlib.sha256()
 with Path(fp).open('rb') as f:
  for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
 return h.hexdigest()
def sha_bytes(blob):return hashlib.sha256(blob).hexdigest()

def verify_manifest(folder, expected=None, extra=()):
 folder=Path(folder)
 p=folder/'MANIFEST.sha256'
 if p.is_symlink() or not p.is_file():raise RuntimeError('T07B_FROZEN_MANIFEST_MISSING '+str(p))
 if expected is not None and sha_file(p)!=expected:raise RuntimeError('T07B_FROZEN_MANIFEST_HASH_CHANGE '+str(p))
 entries={}
 for line in p.read_text('ascii').splitlines():
  m=re.fullmatch(r'([a-fA-F0-9]{64})  ([A-Za-z0-9_.-]+)',line)
  if m is None:raise RuntimeError('T07B_INVALID_MANIFEST_LINE '+str(p))
  digest,name=m.groups()
  if name in entries:raise RuntimeError('T07B_DUPLICATE_MANIFEST_ENTRY '+name)
  fp=folder/name
  if fp.is_symlink() or not fp.is_file() or sha_file(fp)!=digest.lower():
   raise RuntimeError('T07B_FROZEN_FILE_MISMATCH '+str(fp))
  entries[name]=digest.lower()
 for name in extra:
  if (folder/name).is_symlink():raise RuntimeError('T07B_FROZEN_SIDECAR_SYMLINK')
 present={p.name for p in folder.iterdir() if p.is_file() and p.name!='MANIFEST.sha256'}
 if present-set(entries)-set(extra):raise RuntimeError('T07B_UNLISTED_FROZEN_FILES '+str(sorted(present-set(entries)-set(extra))))
 return entries

def frozen_manifest_gate(root):
 root=Path(root)
 if root.name.casefold()!=PROJECT.casefold():raise RuntimeError('T07B_WRONG_PROJECT')
 receipts={}
 for tag in ('T01','T02','T03','T04','T05','T06','T07'):
  extra=('label_dictionary.md',) if tag=='T01' else (('.t03_qc_checkpoint.sqlite',) if tag=='T03' else ())
  e=verify_manifest(root/'outputs'/tag,OLD_MANIFESTS.get(tag),extra)
  receipts[tag]={'manifest_sha256':sha_file(root/'outputs'/tag/'MANIFEST.sha256'),'n_files':len(e)}
  print('T07B_FROZEN_MANIFEST_PASS='+tag+' files='+str(len(e)),flush=True)
 p=root/'outputs/T01/label_dictionary.md'
 if not p.is_file() or p.is_symlink():raise RuntimeError('T07B_T01_DICT_SIDECAR_MISSING')
 receipts['T01_sidecar_sha256']=sha_file(p)
 weights=verify_manifest(root/'models/T04')
 if weights!=EXPECTED_MODEL_T04:raise RuntimeError('T07B_FROZEN_MODEL_T04_MISMATCH')
 receipts['T04_weights_manifest_sha256']=sha_file(root/'models/T04/MANIFEST.sha256')
 return receipts

def snapshot_frozen(root):
 root=Path(root);items={}
 for sub in ('src','tests','configs'):
  for p in (root/sub).iterdir():
   if not p.is_file():continue
   name=p.name
   if (sub=='src' and re.match(r'^t0[1-7]_',name)) or (sub=='tests' and re.match(r'^test_t0[1-7]_',name)) or (sub=='configs' and re.match(r'^t0[1-7]_',name)):
    items[p.relative_to(root).as_posix()]=sha_file(p)
 for p in (root/'plan').rglob('*'):
  if p.is_file():items[p.relative_to(root).as_posix()]=sha_file(p)
 return items

def csv_rows(path):
 with Path(path).open('r',encoding='utf-8-sig',newline='') as f:
  r=csv.DictReader(f)
  if r.fieldnames is None or len(set(r.fieldnames))!=len(r.fieldnames):raise RuntimeError('T07B_BAD_CSV_HEADER '+str(path))
  yield from r

def csv_blob(columns,rows):
 s=io.StringIO(newline='');w=csv.DictWriter(s,fieldnames=columns,extrasaction='raise',lineterminator='\n')
 w.writeheader()
 for row in rows:w.writerow({c:row.get(c,'') for c in columns})
 return s.getvalue().encode('utf-8')

def json_blob(value):return (json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode('utf-8')

def write_immutable(path,blob,verify_only=False):
 p=Path(path)
 if p.is_symlink():raise RuntimeError('T07B_OUTPUT_SYMLINK '+str(p))
 if p.exists():
  if not p.is_file() or sha_file(p)!=sha_bytes(blob):raise RuntimeError('T07B_EXISTING_OUTPUT_CONFLICT '+str(p))
  return 'REUSED'
 if verify_only:raise RuntimeError('T07B_FRESH_OUTPUT_MISSING '+str(p))
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('xb') as f:f.write(blob)
 return 'CREATED'

def emit_outputs(root,blobs,fresh=False):
 folder=Path(root)/'outputs/T07b'
 for k,v in sorted(blobs.items()):
  if not re.fullmatch(r'[a-z][a-z0-9_]*\.(?:csv|json|txt)',k):raise RuntimeError('T07B_BAD_OUTPUT_NAME '+k)
  status=write_immutable(folder/k,v,fresh)
  print(f'T07B_OUTPUT_{status}={k} sha256={sha_bytes(v)}',flush=True)
 manifest=''.join(f'{sha_bytes(v)}  {k}\n' for k,v in sorted(blobs.items())).encode('ascii')
 write_immutable(folder/'MANIFEST.sha256',manifest,fresh)
 present={p.name for p in folder.iterdir() if p.is_file() and p.name!='MANIFEST.sha256'}
 if present!=set(blobs):raise RuntimeError('T07B_OUTPUT_SET_MISMATCH')
 verify_manifest(folder,sha_bytes(manifest))
 print('T07B_MANIFEST_VERIFY_PASS files='+str(len(blobs))+' sha256='+sha_bytes(manifest),flush=True)
 return sha_bytes(manifest)

def canonical_digital_hash(array):
 import numpy as np
 x=np.asarray(array)
 if x.ndim!=2 or not np.issubdtype(x.dtype,np.integer):raise ValueError('T01_DIGITAL_HASH_REQUIRES_INTEGER_2D')
 h=hashlib.sha256()
 h.update(b'A03-T01-RAW-DIGITAL-V1\x00')
 h.update(np.asarray(x.shape,dtype='<u8').tobytes())
 h.update(np.ascontiguousarray(x,dtype='<i8').tobytes())
 return h.hexdigest()

def raw_array_hash(array):
 """Separate dtype-aware, lossless raw-array hash; NOT a T01 digital hash."""
 import numpy as np
 x=np.asarray(array)
 if x.ndim!=2:raise ValueError('T07B_RAW_HASH_REQUIRES_2D')
 if x.dtype.hasobject:raise ValueError('T07B_OBJECT_ARRAY_FORBIDDEN')
 h=hashlib.sha256();h.update(b'A03-T07B-RAW-ARRAY-V1\x00')
 dt=x.dtype.newbyteorder('<')
 h.update(dt.str.encode('ascii'));h.update(b'\x00')
 h.update(np.asarray(x.shape,dtype='<u8').tobytes())
 h.update(np.ascontiguousarray(x.astype(dt,copy=False)).tobytes())
 return h.hexdigest()
