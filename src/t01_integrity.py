"""A03-T01 integrity gate: safe ZIP extraction and official per-file SHA256 verification."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from t01_common import sha256_file, atomic_new, config, check_project, Timer, print_environment, write_csv

EXPECTED_ZIP_SIZES = {'ptb': 1_839_504_686, 'lsas': 2_498_709_074}
DATASETS = ('ptb','lsas')


def safe_zip_path(name):
    if not name or '\\' in name or name.startswith('/') or '\x00' in name:
        raise RuntimeError(f'ZIP_UNSAFE_PATH={name!r}')
    p = PurePosixPath(name)
    if '..' in p.parts or any(part in ('','.') for part in p.parts):
        raise RuntimeError(f'ZIP_UNSAFE_PATH={name!r}')
    if any(':' in part or part.rstrip(' .') != part for part in p.parts):
        raise RuntimeError(f'ZIP_WINDOWS_UNSAFE_PATH={name!r}')
    if any(part.casefold().split('.')[0] in {'con','prn','aux','nul','com1','lpt1'} for part in p.parts):
        raise RuntimeError(f'ZIP_WINDOWS_RESERVED_NAME={name!r}')
    return p


def archive_entries(z: zipfile.ZipFile):
    seen = set(); entries = []
    for info in z.infolist():
        p = safe_zip_path(info.filename)
        key = str(p).casefold()
        if key in seen:
            raise RuntimeError('ZIP_DUPLICATE_PATH='+str(p))
        seen.add(key)
        mode = (info.external_attr >> 16) & 0xffff
        if (mode & 0o170000) == stat.S_IFLNK:
            raise RuntimeError('ZIP_SYMLINK_FORBIDDEN='+str(p))
        if info.flag_bits & 1:
            raise RuntimeError('ZIP_ENCRYPTED_ENTRY_FORBIDDEN='+str(p))
        if not info.is_dir():
            entries.append((info,p))
    if not entries:
        raise RuntimeError('ZIP_EMPTY_ARCHIVE')
    return entries


def read_official_manifest(path):
    expected = {}
    for line_no, line in enumerate(path.read_text(encoding='utf-8-sig',errors='replace').splitlines(),1):
        s = line.strip()
        if not s or s.startswith('#'):
            continue
        m = re.match(r'^([a-fA-F0-9]{64})\s+\*?(.+?)\s*$', s)
        if not m:
            raise RuntimeError(f'INVALID_OFFICIAL_SHA256SUMS line={line_no} file={path}')
        p = safe_zip_path(m.group(2).removeprefix('./'))
        key = str(p)
        if key in expected and expected[key] != m.group(1).lower():
            raise RuntimeError(f'CONFLICTING_OFFICIAL_SUMS={key}')
        expected[key] = m.group(1).lower()
    if not expected:
        raise RuntimeError('EMPTY_OFFICIAL_SHA256SUMS='+str(path))
    return expected


def resolve_manifest(expected, extracted, archive_paths=None):
    """Map official paths to files without guessing between repeated basenames.

    Prefer the exact manifest path, then that path below the single directory
    enclosing the ZIP archive. Only if neither exists, accept a *unique*
    suffix match. Do not select paths by their hash or by directory order.
    """
    files = set(extracted)
    archive = list(archive_paths) if archive_paths is not None else list(extracted)
    archive_root = None
    if archive and all(len(p.parts) >= 2 for p in archive):
        roots = {p.parts[0] for p in archive}
        if len(roots) == 1:
            archive_root = next(iter(roots))
    suffix = defaultdict(list)
    for p in files:
        for i in range(len(p.parts)):
            suffix['/'.join(p.parts[i:])].append(p)
    resolution = {}; missing = []; ambiguity = []
    for logical in sorted(expected):
        direct = Path(*PurePosixPath(logical).parts)
        anchored = Path(archive_root) / direct if archive_root else None
        if direct in files:
            resolution[logical] = direct
        elif anchored is not None and anchored in files:
            resolution[logical] = anchored
        else:
            candidates = sorted(suffix.get(logical, []), key=str)
            if len(candidates) == 1:
                resolution[logical] = candidates[0]
            elif not candidates:
                missing.append(logical)
            else:
                ambiguity.append((logical, [str(x) for x in candidates]))
    inverse = defaultdict(list)
    for a, b in resolution.items():
        inverse[b].append(a)
    for p, aliases in inverse.items():
        if len(aliases) > 1:
            ambiguity.append((str(p), sorted(aliases)))
    return resolution, missing, sorted(ambiguity), sorted(files-set(resolution.values()), key=str)


def extract_safe(z, files, destination):
    root = destination.resolve()
    need = 0
    for info, sub in files:
        target = root.joinpath(*sub.parts)
        if not target.is_file():
            need += info.file_size
    free = shutil.disk_usage(root.parent).free
    if need > free:
        raise RuntimeError(f'INSUFFICIENT_DISK_FOR_EXTRACTION required={need} free={free}')
    print(f'EXTRACTION_NEEDS_BYTES={need} DISK_FREE_BYTES={free}',flush=True)
    extracted_n=0; reused_n=0
    for idx,(info, sub) in enumerate(files,1):
        out = root.joinpath(*sub.parts)
        if not out.resolve().is_relative_to(root):
            raise RuntimeError('ZIP_PATH_TRAVERSAL_BLOCKED='+str(sub))
        if out.is_symlink() or any(p.is_symlink() for p in out.parents if p != root.parent):
            raise RuntimeError('SYMLINK_PATH_BLOCKED='+str(out))
        if out.exists():
            if not out.is_file() or out.stat().st_size != info.file_size:
                raise RuntimeError('EXISTING_EXTRACTED_FILE_CONFLICT='+str(out))
            # Existing file is not overwritten; the mandatory official hash audit follows.
            reused_n+=1
        else:
            out.parent.mkdir(parents=True,exist_ok=True)
            # The 'x' flag prevents races and overwriting files in an existing raw directory.
            try:
                with z.open(info,'r') as src, out.open('xb') as dst:
                    shutil.copyfileobj(src,dst,length=1024*1024)
            except Exception:
                # Incomplete files remain for diagnosis, not silently deleted/replaced.
                raise RuntimeError('ZIP_EXTRACT_FAILED_AT='+str(out))
            extracted_n+=1
        if idx%5000==0:
            print(f'EXTRACT_PROGRESS={idx}/{len(files)} new={extracted_n} existing={reused_n}',flush=True)
    return extracted_n,reused_n


def verify_manifest(expected, raw, listed_archive):
    # All extracted files, not merely archive names, are checked for unexpected additions.
    extracted = sorted([p.relative_to(raw) for p in raw.rglob('*') if p.is_file()],key=str)
    resolution, missing, ambiguous, extras = resolve_manifest(expected, extracted, [p for _, p in listed_archive])
    # An omitted ZIP top directory can be handled, but ambiguous suffixes cannot.
    mismatch = []; ok = 0
    for idx,logical in enumerate(sorted(resolution),1):
        if any(logical in item[0:1] for item in ambiguous):
            continue
        actual = sha256_file(raw/resolution[logical])
        if actual == expected[logical]: ok+=1
        else: mismatch.append((logical,actual,expected[logical]))
        if idx%5000==0:
            print(f'SHA256_PROGRESS={idx}/{len(resolution)} ok={ok} mismatch={len(mismatch)}',flush=True)
    print(f'SHA256_AUDIT ok={ok} mismatch={len(mismatch)} missing={len(missing)} '
          f'ambiguous={len(ambiguous)} unlisted={len(extras)}',flush=True)
    return dict(ok=ok,mismatch=mismatch,missing=missing,ambiguous=ambiguous,
                unlisted=[str(x) for x in extras],expected=len(expected),
                archived_files=len(listed_archive),extracted_files=len(extracted))


def make_read_only(root):
    if sys.platform == 'win32':
        cmd = ['attrib.exe','+R','/S','/D',str(root/'*')]
        proc = subprocess.run(cmd,capture_output=True,text=True)
        if proc.returncode:
            raise RuntimeError('SET_READONLY_FAILED='+proc.stderr)
    else:
        for p in root.rglob('*'):
            if p.is_file():
                p.chmod(p.stat().st_mode & ~0o222)
    print('RAW_SET_READONLY=PASS path='+str(root),flush=True)


def run(project_root):
    project_root=Path(project_root).resolve()
    check_project(project_root)
    c=config(project_root)
    timer=Timer(); results={}
    print('INTEGRITY_SCRIPT_SHA256='+sha256_file(Path(__file__)),flush=True)
    print('INTEGRITY_CONFIG_SHA256='+sha256_file(project_root/'configs/t01_paths.yaml'),flush=True)
    for d in DATASETS:
        path = c[d+'_zip']; official = c[d+'_official_sums']; raw = c[d+'_raw']
        if not path.is_file() or not official.is_file():
            raise RuntimeError(f'SOURCE_MISSING dataset={d} zip={path.exists()} official={official.exists()}')
        if path.stat().st_size != EXPECTED_ZIP_SIZES[d]:
            raise RuntimeError(f'ZIP_SIZE_MISMATCH dataset={d} found={path.stat().st_size} expected={EXPECTED_ZIP_SIZES[d]}')
        h = sha256_file(path)
        print(f'ZIP_SHA256 dataset={d} bytes={path.stat().st_size} sha256={h}',flush=True)
        hash_line = f'{h}  zips/{path.name}\n'.encode('ascii')
        atomic_new(c[d+'_zip_hash'],hash_line)
        sums=read_official_manifest(official)
        with zipfile.ZipFile(path) as z:
            files=archive_entries(z)
            raw.mkdir(parents=True,exist_ok=True)
            extract_safe(z,files,raw)
        result=verify_manifest(sums,raw,files)
        result.update(zip_sha256=h,archive_name=path.name,source_sums_sha256=sha256_file(official))
        results[d]=result
        if result['mismatch'] or result['missing'] or result['ambiguous']:
            print('INTEGRITY_GATE=FAIL dataset='+d,flush=True)
            fail_report=project_root/'reports'/f'NCHU_5090_A03-T01_INTEGRITY_FAIL_{d}.json'
            atomic_new(fail_report,(json.dumps(result,sort_keys=True,indent=2)+'\n').encode('utf-8'))
            print('INTEGRITY_FAILURE_REPORT='+str(fail_report),flush=True)
            # Gate is global. Never enter label/signal audit if either dataset fails.
            raise RuntimeError('INTEGRITY_GATE=FAIL dataset='+d+' details='+json.dumps(result)[:4000])
        # Unlisted files are documented; official missing/mismatches are hard stops.
        make_read_only(raw)
        print('DATASET_INTEGRITY_PASS='+d,flush=True)
    rows=[]
    for d,v in sorted(results.items()):
        rows.append(dict(dataset=d,sha256=v['zip_sha256'],official_sha256=v['source_sums_sha256'],
                         expected_files=v['expected'],ok=v['ok'],mismatch_count=len(v['mismatch']),
                         missing_count=len(v['missing']),ambiguous_count=len(v['ambiguous']),
                         unlisted_count=len(v['unlisted']),unlisted_files='|'.join(v['unlisted'])))
    columns=['dataset','sha256','official_sha256','expected_files','ok','mismatch_count','missing_count',
             'ambiguous_count','unlisted_count','unlisted_files']
    write_csv(c['outputs'],'integrity_verification.csv',columns,rows)
    print('INTEGRITY_GATE=PASS '+timer.summary(),flush=True)
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--project-root',required=True)
    args=p.parse_args()
    try:
        print_environment()
        run(args.project_root)
    except Exception as e:
        print('INTEGRITY_GATE=FAIL reason='+str(e),file=sys.stderr,flush=True)
        sys.exit(2)
