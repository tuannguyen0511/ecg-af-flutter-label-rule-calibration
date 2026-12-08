"""Validate pinned benchmark ZIP and extract exactly two verified source references."""
from __future__ import annotations
import argparse,hashlib,json,os,stat,sys,time,zipfile
from pathlib import Path

COMMIT='cdbf4e66d7e57d9b6a2657b6024716212b8d0afa'
FILES={'code/models/xresnet1d.py':'5b41427668076363ece1787cb24465de9c1c208c',
       'code/models/basic_conv1d.py':'dd666482583fa705006d57e8728e7e25c0a6d6e8'}

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()

def archive_extract(archive:Path,repo:Path):
    if not archive.is_file():raise RuntimeError('BENCHMARK_ZIP_MISSING')
    source_zip_sha=digest(archive)
    required={}
    with zipfile.ZipFile(archive) as z:
        # Disallow zip slip and symlinks; only two source files are extracted.
        names=set()
        for x in z.infolist():
            p=Path(x.filename.replace('\\','/'))
            if p.is_absolute() or '..' in p.parts or x.filename.startswith('/') or ':' in x.filename:
                raise RuntimeError('UPSTREAM_ARCHIVE_PATH_TRAVERSAL')
            if stat.S_ISLNK(x.external_attr>>16):raise RuntimeError('UPSTREAM_ARCHIVE_SYMLINK')
            if x.filename in names:raise RuntimeError('UPSTREAM_ZIP_DUPLICATE_MEMBER '+x.filename)
            names.add(x.filename)
            for rel in FILES:
                if x.filename.endswith('/'+rel):
                    parts=x.filename.split('/')
                    if len(parts)!=1+len(rel.split('/')):raise RuntimeError('UPSTREAM_ZIP_NESTED_SOURCE')
                    required.setdefault(rel,[]).append(x)
        for rel,expected in FILES.items():
            matches=required.get(rel,[])
            if len(matches)!=1:raise RuntimeError('UPSTREAM_ZIP_SOURCE_MEMBER_COUNT '+rel+' '+str(len(matches)))
            info=matches[0]
            if info.file_size>200_000:raise RuntimeError('UPSTREAM_SOURCE_SIZE_UNEXPECTED '+rel)
            data=z.read(info)
            git=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
            if git!=expected:raise RuntimeError('UPSTREAM_GIT_BLOB_MISMATCH '+rel+' '+git)
            target=repo/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                if target.read_bytes()!=data:raise RuntimeError('UPSTREAM_SOURCE_PREEXISTING_CONFLICT '+rel)
            else:
                with target.open('xb') as f:f.write(data)
    receipts={'benchmark_repository':'helme/ecg_ptbxl_benchmarking','commit':COMMIT,'archive_sha256':source_zip_sha,
              'sources':FILES}
    for name,content in [('T04_VERIFIED_COMMIT.txt',COMMIT+'\n'),
                          ('T04_ARCHIVE_SHA256.txt',source_zip_sha+'\n'),
                          ('T04_PINNED_SOURCE_RECEIPT.json',json.dumps(receipts,sort_keys=True,indent=2)+'\n')]:
        p=repo/name
        if p.exists():
            if p.read_text(encoding='utf-8')!=content:raise RuntimeError('UPSTREAM_RECEIPT_CONFLICT '+name)
        else:
            with p.open('x',encoding='utf-8',newline='\n') as f:f.write(content)
    print('T04_UPSTREAM_ZIP_SHA256='+source_zip_sha,flush=True)
    print('T04_UPSTREAM_COMMIT_PIN_VERIFIED='+COMMIT,flush=True)
    print('T04_SOURCE_BLOBS_VERIFIED='+json.dumps(FILES,sort_keys=True),flush=True)
    return receipts

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--archive',required=True)
    ap.add_argument('--repo',required=True)
    args=ap.parse_args()
    archive_extract(Path(args.archive),Path(args.repo))
if __name__=='__main__':
    try:main()
    except Exception as e:print('T04_E1_SOURCE_FAIL='+type(e).__name__+': '+str(e),file=sys.stderr,flush=True);sys.exit(2)
