"""A03-T01 common utilities. No network, models, or signal transformations."""
from __future__ import annotations
import ast
import csv
import hashlib
import json
import os
import platform
import re
import sys
import time
from collections import Counter
from pathlib import Path

PROJECT = 'NCHU_5090_A03'
TASK = 'T01'

def sha256_file(path: Path, block=4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fp:
        while True:
            b = fp.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def config(project_root: Path):
    root = project_root.resolve()
    if root.name.casefold() != PROJECT.casefold():
        raise RuntimeError(f'PROJECT_CONTEXT_MISMATCH=BLOCKED project_root={root}')
    c = root / 'configs/t01_paths.yaml'
    d = {}
    for line in c.read_text(encoding='utf-8-sig').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        key, sep, value = line.partition(':')
        if not sep or not re.fullmatch(r'[a-z_]+', key):
            raise RuntimeError(f'Invalid config line: {line}')
        value = value.strip().strip('"\'')
        if not value or Path(value).is_absolute() or '..' in Path(value).parts or '\\' in value:
            raise RuntimeError(f'Unsafe relative path in config: {key}')
        d[key] = value
    required = ['project_dir','shared_dir','ptb_zip','ptb_official_sums','ptb_zip_hash','ptb_raw',
                'lsas_zip','lsas_official_sums','lsas_zip_hash','lsas_raw','outputs','report']
    if set(required) != set(d):
        raise RuntimeError(f'Unexpected/missing config keys: {set(required)^set(d)}')
    parent = root.parent
    if (parent / d['project_dir']).resolve() != root:
        raise RuntimeError('PROJECT_CONTEXT_MISMATCH=BLOCKED project configuration does not match root')
    for key in required:
        target = (parent / d[key]).resolve()
        if not target.is_relative_to(parent):
            raise RuntimeError('Unsafe target path')
    return {k:(parent / v).resolve() for k,v in d.items()}

def check_project(project_root: Path):
    if project_root.name.casefold() != PROJECT.casefold():
        raise RuntimeError('PROJECT_CONTEXT_MISMATCH=BLOCKED')
    plan = project_root / 'plan' / '03_Ke_hoach_ECG_12_chuyen_dao.md'
    if not plan.is_file():
        raise RuntimeError(f'PROJECT_CONTEXT_UNVERIFIED=BLOCKED missing approved plan: {plan}')
    st = project_root / 'PROJECT_STATE.md'
    if st.exists():
        text = st.read_text(encoding='utf-8-sig', errors='replace')
        # Only explicit, reliably labeled project fields are checked.
        vals = re.findall(r'(?im)^\s*(?:project_id|project\s*id)\s*[:=]\s*[`\"\']?([A-Za-z0-9_-]+)', text)
        if vals and any(v.casefold() != PROJECT.casefold() for v in vals):
            raise RuntimeError(f'PROJECT_CONTEXT_MISMATCH=BLOCKED state project_id={vals}')
        vals = re.findall(r'(?im)^\s*(?:task_id|active_task)\s*[:=]\s*[`\"\']?([A-Za-z0-9_-]+)', text)
        if vals and not any(v.upper() in ('T01','A03-T01','NCHU_5090_A03-T01') for v in vals):
            raise RuntimeError(f'PROJECT_CONTEXT_UNVERIFIED=BLOCKED state task_id={vals}')

def atomic_new(path: Path, content: bytes) -> str:
    """Never overwrite a different existing artifact, including on reruns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256_bytes(content)
    if path.exists():
        if sha256_file(path) != digest:
            raise RuntimeError(f'OUTPUT_CONFLICT=BLOCKED existing file differs: {path}')
        return 'REUSED'
    try:
        with path.open('xb') as fp:
            fp.write(content)
    except FileExistsError:
        if sha256_file(path) != digest:
            raise
        return 'REUSED'
    return 'WRITTEN'

def csv_bytes(fieldnames, rows):
    import io
    s = io.StringIO(newline='')
    w = csv.DictWriter(s, fieldnames=fieldnames, lineterminator='\n', extrasaction='ignore')
    w.writeheader()
    for row in rows:
        w.writerow({k: str(row.get(k, '')) if row.get(k, '') is not None else '' for k in fieldnames})
    return s.getvalue().encode('utf-8')

def write_csv(out: Path, name: str, columns, rows):
    return atomic_new(out/name, csv_bytes(columns, rows))

def flag_string(items):
    return '|'.join(sorted(set(str(x) for x in items if str(x))))

def parse_scp_dict(value):
    if isinstance(value, dict):
        d = value
    else:
        if value is None or str(value).strip().lower() in ('nan', 'none', ''):
            raise ValueError('empty scp_codes')
        d = ast.literal_eval(str(value))
    if not isinstance(d, dict):
        raise ValueError('scp_codes is not a dictionary')
    result = {}
    for k,v in d.items():
        if not isinstance(k,str) or not k.strip():
            raise ValueError('invalid SCP code')
        n = float(v)
        if not (0 <= n <= 100) or not __import__('math').isfinite(n):
            raise ValueError('invalid likelihood')
        result[k.strip()] = n
    return result

def parse_dx(value):
    if value is None:
        return []
    vals = [x.strip() for x in re.split('[,;|]', str(value))]
    return sorted(set(x for x in vals if x and x.lower() not in ('nan','none','unknown','na','n/a')))

def category(af, afl, readable=True):
    if not readable:
        return 'unreadable'
    if af and afl:
        return 'AF_and_AFL'
    if af:
        return 'AF_only'
    if afl:
        return 'AFL_only'
    return 'neither'

CATS = ('AF_only','AFL_only','AF_and_AFL','neither','unreadable')

def number_or_none(v):
    if v is None:
        return None
    s = str(v).strip()
    if s.lower() in ('','nan','none','unknown','na','n/a','-1'):
        return None
    try:
        x = float(s)
        if not __import__('math').isfinite(x):
            return None
        return x
    except (ValueError,TypeError):
        return None

def adult_status(age):
    if age is None:
        return 'missing_age'
    return 'age_ge_18' if age >= 18 else 'age_below_18'

def scalar(v):
    if v is None:
        return ''
    return str(int(v)) if isinstance(v,float) and v.is_integer() else str(v)

def peak_rss_mb():
    if sys.platform == 'win32':
        try:
            import ctypes
            from ctypes import wintypes
            class PMC(ctypes.Structure):
                _fields_ = [('cb', wintypes.DWORD),('PageFaultCount',wintypes.DWORD),
                           ('PeakWorkingSetSize',ctypes.c_size_t),('WorkingSetSize',ctypes.c_size_t),
                           ('QuotaPeakPagedPoolUsage',ctypes.c_size_t),('QuotaPagedPoolUsage',ctypes.c_size_t),
                           ('QuotaPeakNonPagedPoolUsage',ctypes.c_size_t),('QuotaNonPagedPoolUsage',ctypes.c_size_t),
                           ('PagefileUsage',ctypes.c_size_t),('PeakPagefileUsage',ctypes.c_size_t)]
            m = PMC(); m.cb = ctypes.sizeof(m)
            if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(),
                                                        ctypes.byref(m),m.cb):
                return round(m.PeakWorkingSetSize/1048576,2)
        except Exception:
            pass
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(r/(1024 if sys.platform != 'darwin' else 1048576),2)
    except Exception:
        return None

def print_environment():
    print('PROJECT_ID='+PROJECT+' TASK_ID='+TASK)
    print('PYTHON='+sys.version.split()[0]+' OS='+platform.platform())
    import numpy, pandas, wfdb
    print('NUMPY='+numpy.__version__+' PANDAS='+pandas.__version__+' WFDB='+wfdb.__version__)

class Timer:
    def __init__(self):self.start=time.monotonic()
    def summary(self):return f'runtime_s={time.monotonic()-self.start:.2f} peak_ram_mb={peak_rss_mb()}'
