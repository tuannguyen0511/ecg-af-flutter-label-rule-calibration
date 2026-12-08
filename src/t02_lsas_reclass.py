"""NCHU_5090_A03-T02. Read-only LSAS Dx category correction and evidence tables.

T01 labels and prior WFDB signal checks are reused only after a complete T01
SHA-256 manifest check. All source headers and mapping data remain read-only.
No waveform modification, threshold, split, model, or external lookup.
"""
from __future__ import annotations
import argparse
import csv
import ctypes
from ctypes import wintypes
import hashlib
import io
import itertools
import json
import math
import os
import platform
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = 'NCHU_5090_A03'
TASK = 'T02'
AF = '164889003'
AFL = '164890007'
EXPECTED_N = 45152
EXPECTED_AF = 1780
EXPECTED_AFL = 8060
EXPECTED_T01_MANIFEST = '379c46c355daa88efa2a8672ffe9c84eb257e5941975dff023c0c7c009ffe775'
CATS = ('AF_only', 'AFL_only', 'AF_and_AFL', 'neither', 'unreadable')
AGE_BUCKETS = ('all', 'age_ge_18', 'age_zero', 'age_below_18', 'missing_age')
PGRID = ('0.05', '0.10', '0.20', '0.30', '0.50')


def sha_file(path, chunk=1024 * 1024):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def csv_blob(columns, rows):
    target = io.StringIO(newline='')
    writer = csv.DictWriter(target, fieldnames=columns, lineterminator='\n', extrasaction='ignore')
    writer.writeheader()
    for row in rows:
        writer.writerow({k: '' if row.get(k) is None else row.get(k, '') for k in columns})
    return target.getvalue().encode('utf-8')


def load_csv(path, mandatory=()):
    with Path(path).open('r', encoding='utf-8-sig', newline='') as f:
        rdr = csv.DictReader(f)
        cols = rdr.fieldnames or []
        if not set(mandatory).issubset(cols):
            raise RuntimeError('INPUT_SCHEMA_MISSING_COLUMNS ' + str(path) + ' ' +
                               ','.join(sorted(set(mandatory) - set(cols))))
        return list(rdr)


def verify_manifest(directory, expected_sha=None, required=()):
    directory = Path(directory)
    manifest = directory / 'MANIFEST.sha256'
    if not manifest.is_file():
        raise RuntimeError('INPUT_MANIFEST_MISSING ' + str(manifest))
    digest = sha_file(manifest)
    if expected_sha and digest != expected_sha:
        raise RuntimeError('INPUT_MANIFEST_FINGERPRINT_MISMATCH expected=' + expected_sha + ' actual=' + digest)
    names = set()
    for row in manifest.read_text(encoding='ascii').splitlines():
        m = re.fullmatch(r'([0-9a-f]{64})  ([A-Za-z0-9_.-]+\.csv)', row)
        if not m:
            raise RuntimeError('INPUT_MANIFEST_INVALID_ROW')
        expected, name = m.groups()
        if name in names:
            raise RuntimeError('INPUT_MANIFEST_DUPLICATE ' + name)
        names.add(name)
        f = directory / name
        if not f.is_file() or f.is_symlink():
            raise RuntimeError('INPUT_MANIFEST_MISSING_OR_LINK ' + name)
        got = sha_file(f)
        if got != expected:
            raise RuntimeError('INPUT_SHA256_FAIL ' + name + ' expected=' + expected + ' actual=' + got)
    if set(required) - names:
        raise RuntimeError('INPUT_MANIFEST_REQUIRED_FILES_MISSING ' + str(sorted(set(required) - names)))
    if {f.name for f in directory.glob('*.csv')} != names:
        raise RuntimeError('INPUT_MANIFEST_UNLISTED_CSV')
    if not names:
        raise RuntimeError('INPUT_MANIFEST_EMPTY')
    return digest, len(names)


def audit_root(root):
    root = Path(root).resolve()
    if root.name.lower() != PROJECT.lower():
        raise RuntimeError('PROJECT_CONTEXT_MISMATCH=BLOCKED')
    plan = root / 'plan/03_Ke_hoach_ECG_12_chuyen_dao.md'
    if not plan.is_file():
        raise RuntimeError('PROJECT_CONTEXT_UNVERIFIED=BLOCKED no approved plan')
    state = root / 'PROJECT_STATE.md'
    if state.is_file():
        txt = state.read_text(encoding='utf-8-sig', errors='replace')
        ids = re.findall(r'(?im)^\s*(?:project_id|project\s*id)\s*[:=]\s*[`\"\']?([A-Za-z0-9_-]+)', txt)
        if any(x.upper() != PROJECT.upper() for x in ids):
            raise RuntimeError('PROJECT_CONTEXT_MISMATCH=BLOCKED state project ID')
        tasks = re.findall(r'(?im)^\s*(?:task_id|active_task)\s*[:=]\s*[`\"\']?([A-Za-z0-9_-]+)', txt)
        if tasks and not all(x.upper() in {'T01', 'T02', PROJECT + '-T01', PROJECT + '-T02', 'A03-T01', 'A03-T02'} for x in tasks):
            raise RuntimeError('PROJECT_CONTEXT_UNVERIFIED=BLOCKED state active task')
    cfg = root / 'configs/t01_paths.yaml'
    if not cfg.is_file():
        raise RuntimeError('T01_CONFIG_NOT_FOUND')
    paths = {}
    for line in cfg.read_text(encoding='utf-8-sig').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        k, sep, v = line.partition(':')
        if not sep:
            raise RuntimeError('T01_CONFIG_SCHEMA_ERROR')
        paths[k.strip()] = v.strip().strip('\"\'')
    research = root.parent.resolve()
    if paths.get('project_dir') != PROJECT:
        raise RuntimeError('PROJECT_CONTEXT_MISMATCH=BLOCKED T01 config')
    relative = paths.get('lsas_raw', '')
    if not relative or Path(relative).is_absolute() or '\\' in relative or '..' in Path(relative).parts:
        raise RuntimeError('T01_CONFIG_UNSAFE_LSAS_PATH')
    raw = (research / relative).resolve()
    if not raw.is_relative_to(research) or not raw.is_dir():
        raise RuntimeError('LSAS_RAW_DIRECTORY_MISSING_OR_UNSAFE')
    return root, raw, cfg


def read_header(header):
    values = defaultdict(list)
    with Path(header).open('r', encoding='utf-8-sig', errors='replace') as f:
        for line in f:
            if not line.lstrip().startswith('#'):
                continue
            key, separator, value = line.lstrip()[1:].strip().partition(':')
            if separator:
                values[key.strip().lower()].append(value.strip())
    return values


def parse_header_dx(fields):
    if 'dx' not in fields:
        return [], 'DX_MISSING', []
    raw_values = ','.join(fields['dx'])
    if not raw_values.strip():
        return [], 'DX_EMPTY', []
    values = [token.strip() for token in re.split(r'[,;|]', raw_values)]
    # Unknown numeric Dx codes (including '0') remain valid unmapped codes.
    # Non-numeric tokens are not interpretable as SNOMED identifiers.
    invalid = sorted(set(x for x in values if x and not re.fullmatch(r'[0-9]+', x)))
    valid = sorted(set(x for x in values if re.fullmatch(r'[0-9]+', x)), key=lambda x:(len(x),x))
    if invalid:
        return valid, 'DX_UNPARSEABLE', invalid
    if not valid:
        return [], 'DX_EMPTY', []
    return valid, 'DX_OK', []


def age_bucket(value):
    s = str(value or '').strip()
    if s.lower() in {'', 'nan', 'none', 'unknown', 'na', 'n/a', '-1'}:
        return 'missing_age'
    try:
        number = float(s)
    except ValueError:
        return 'missing_age'
    if not math.isfinite(number):
        return 'missing_age'
    if number == 0:
        return 'age_zero'
    if number >= 18:
        return 'age_ge_18'
    if 1 <= number < 18:
        return 'age_below_18'
    # Explicitly fail rather than silently classify out-of-domain values.
    raise RuntimeError('AGE_NOT_IN_DECLARED_BUCKETS value=' + s)


def category_v2(codes, dx_status, signal_status, n_leads, signal_error):
    code_set = set(codes)
    af = AF in code_set
    afl = AFL in code_set
    if dx_status != 'DX_OK' or signal_status != 'OK' or n_leads != '12' or signal_error:
        cat = 'unreadable'
    elif af and afl:
        cat = 'AF_and_AFL'
    elif af:
        cat = 'AF_only'
    elif afl:
        cat = 'AFL_only'
    else:
        cat = 'neither'
    return cat, af, afl


def unique_by_id(rows, what):
    output = {}
    for r in rows:
        rid = r.get('record_id', '').replace('\\', '/')
        if not rid or rid in output:
            raise RuntimeError('DUPLICATE_OR_EMPTY_RECORD_ID ' + what + ' ' + rid)
        output[rid] = r
    return output


def select_mapping(raw, label_dict):
    matched = {r['source_file'].replace('\\', '/') for r in label_dict
               if r['dataset'] == 'lsas' and Path(r['source_file'].replace('\\', '/')).name.lower() == 'conditionnames_snomed-ct.csv'}
    if len(matched) == 1:
        rel = matched.pop()
        if rel.startswith('/') or '..' in Path(rel).parts or ':' in rel:
            raise RuntimeError('UNSAFE_MAPPING_REFERENCE')
        path = (raw / rel).resolve()
        if not path.is_relative_to(raw.resolve()) or not path.is_file():
            raise RuntimeError('LSAS_MAPPING_REFERENCE_NOT_FOUND ' + rel)
        return path
    found = sorted(raw.rglob('ConditionNames_SNOMED-CT.csv'))
    if len(found) != 1:
        raise RuntimeError('LSAS_MAPPING_NOT_UNIQUE count=' + str(len(found)))
    return found[0]


def parse_mapping(path):
    """Read every original mapping row; conflicting descriptors are evidence, not a Dx error.

    A SNOMED code may appear on multiple lines. Its *membership* in the source
    mapping remains unambiguous, even when descriptions, acronyms or rhythm flags
    differ. All original rows, with source CSV line numbers, are retained in
    source_row (JSON array). No row is selected as the authoritative meaning.
    """
    rows = load_csv(path)
    if not rows:
        raise RuntimeError('LSAS_MAPPING_EMPTY')
    columns = list(rows[0])
    code_cols = [c for c in columns if any(x in c.lower() for x in ('snomed', 'code', 'dx'))]
    name_cols = [c for c in columns if any(x in c.lower() for x in ('description', 'full name', 'condition', 'diagnosis', 'name', 'acronym'))]
    if not code_cols or not name_cols:
        raise RuntimeError('LSAS_MAPPING_NO_CODE_OR_NAME_COLUMN')
    code_col = code_cols[0]
    rhythm_cols = [c for c in columns if c.lower().strip() in ('rhythm', 'is_rhythm', 'rhythm_type', 'category', 'type')]
    rhythm_col = rhythm_cols[0] if rhythm_cols else None
    groups = defaultdict(list)
    for line_no, row in enumerate(rows, start=2):
        code = str(row[code_col]).strip()
        if not re.fullmatch(r'[0-9]+', code):
            continue
        name = ' | '.join(str(row[c]).strip() for c in name_cols)
        descriptor = str(row[rhythm_col]).lower().strip() if rhythm_col else ''
        if rhythm_col:
            kind = ('SOURCE_EXPLICIT_RHYTHM' if descriptor in
                    {'1', 'true', 'yes', 'rhythm', 'rhythm-type', 'rhythm_type'}
                    or 'rhythm' in descriptor else 'SOURCE_OTHER_OR_UNSPECIFIED')
        else:
            # Keyword only, not a clinical taxonomy.
            terms = r'\b(rhythm|arrhythmia|fibrillation|flutter|tachycardia|bradycardia|premature|bigeminy|trigeminy|ectopic|escape|block|sinus|extrasystol|contraction|beat)\b'
            kind = ('DESCRIPTION_KEYWORD_CANDIDATE' if re.search(terms, name, flags=re.I)
                    else 'NOT_FLAGGED_BY_KEYWORDS')
        groups[code].append((line_no, dict(row), name, kind))
    info = {}
    for code in sorted(groups, key=lambda x:(len(x),x)):
        items = groups[code]
        raw_rows = [item[1] for item in items]
        names = sorted(set(item[2] for item in items))
        scopes = set(item[3] for item in items)
        # Explicitly flag scope conflicts, rather than silently taking the
        # first/last row or treating the code as unmapped.
        scope = next(iter(scopes)) if len(scopes) == 1 else 'SOURCE_ROWS_CONFLICTING_RHYTHM_SCOPE'
        source_rows = json.dumps(
            [{'csv_line': item[0], 'fields': item[1]} for item in items],
            sort_keys=True, ensure_ascii=False, separators=(',', ':'))
        distinct_rows = {json.dumps(row, sort_keys=True, ensure_ascii=False)
                         for row in raw_rows}
        info[code] = {
            'code': code, 'name': ' || '.join(names), 'rhythm_scope': scope,
            'source_row': source_rows,
            'mapping_row_count': len(items),
            'mapping_inconsistent': int(len(distinct_rows) > 1),
            'mapping_distinct_row_count': len(distinct_rows),
        }
    if not {AF, AFL}.issubset(info):
        raise RuntimeError('AF_AFL_CODES_NOT_PRESENT_IN_SOURCE_MAPPING')
    return info, rhythm_col or ''


def record_numeric_block(rid):
    base = Path(rid.replace('\\', '/')).name
    m = re.search(r'([0-9]+)$', base)
    if not m:
        return 'ID_NOT_NUMERIC', ''
    n = int(m.group(1))
    b = (n // 1000) * 1000
    return f'{b:09d}-{b+999:09d}', n


def source_batches(rid):
    p = rid.replace('\\', '/').split('/')
    if 'WFDBRecords' not in p:
        return 'BATCH_NOT_FOUND', 'BATCH_NOT_FOUND'
    i = p.index('WFDBRecords')
    return (p[i+1] if i+1<len(p) else 'BATCH_NOT_FOUND',
            p[i+2] if i+2<len(p) else 'BATCH_NOT_FOUND')


def derive_record(rid, old, sig, fields, known):
    dx, dx_state, invalid = parse_header_dx(fields)
    if 'raw' != sig.get('variant'):
        raise RuntimeError('LSAS_SIGNAL_VARIANT_NOT_RAW ' + rid)
    status = sig.get('status', '')
    n_leads = sig.get('n_leads', '')
    error = sig.get('error', '')
    v2, af, afl = category_v2(dx,dx_state,status,n_leads,error)
    if old.get('category') not in CATS:
        raise RuntimeError('UNKNOWN_T01_CATEGORY ' + rid)
    age = (fields.get('age') or [''])[0]
    sex = (fields.get('sex') or [''])[0]
    unmapped = sorted(set(dx) - known)
    a1, a2 = source_batches(rid)
    block, numeric_id = record_numeric_block(rid)
    t01_dx = {x for x in old.get('all_rhythm_codes','').split('|') if x}
    header_discrepancy = int(set(dx) != t01_dx)
    return dict(record_id=rid,source_header=old['source_header'],dx_codes='|'.join(dx),
                dx_status=dx_state,invalid_dx_tokens='|'.join(invalid),
                unmapped_codes='|'.join(unmapped),has_unmapped_codes=int(bool(unmapped)),
                af_code_present=int(af),afl_code_present=int(afl),
                category_t01=old['category'],category_v2=v2,
                category_changed=int(old['category']!=v2),
                age=age,age_status=age_bucket(age),sex=sex,
                signal_status=status,signal_n_leads=n_leads,signal_error=error,
                header_t01_dx_disagreement=header_discrepancy,
                batch_1=a1,batch_2=a2,record_id_block_1000=block,record_id_numeric=numeric_id)


def metric_counts(records, category_key='category_v2'):
    count = Counter(r[category_key] for r in records)
    return {'N':len(records), **{k:count[k] for k in CATS},
            'AF_code_present':sum(int(r['af_code_present']) for r in records),
            'AFL_code_present':sum(int(r['afl_code_present']) for r in records),
            'unmapped_present':sum(int(r['has_unmapped_codes']) for r in records)}


def count_age_tables(records):
    out = []
    transitions = []
    for subset in AGE_BUCKETS:
        recs = records if subset == 'all' else [r for r in records if r['age_status']==subset]
        a, b = metric_counts(recs,'category_v2'), metric_counts(recs,'category_t01')
        out.append({'analysis_unit':'record','age_subset':subset,'N':len(recs),
                    **{'v2_'+k:v for k,v in a.items() if k!='N'},
                    **{'t01_'+k:v for k,v in b.items() if k in CATS}})
        pair = Counter((r['category_t01'],r['category_v2']) for r in recs)
        for t01 in CATS:
            for v2 in CATS:
                transitions.append(dict(age_subset=subset,category_t01=t01,
                                        category_v2=v2,N=pair[(t01,v2)]))
    return out, transitions


def unmapped_inventory(records):
    code_to_rows = defaultdict(list)
    for r in records:
        for code in r['unmapped_codes'].split('|'):
            if code:
                code_to_rows[code].append(r)
    output=[]
    for code in sorted(code_to_rows,key=lambda x:(len(x),x)):
        recs=code_to_rows[code]
        output.append(dict(unmapped_code=code,record_count=len(recs),
                           with_AF_code=sum(int(r['af_code_present']) for r in recs),
                           with_AFL_code=sum(int(r['afl_code_present']) for r in recs),
                           with_both_codes=sum(int(r['af_code_present']) and int(r['afl_code_present']) for r in recs)))
    return output


def co_coding_tables(records, mapping):
    co = defaultdict(lambda: [0,0,0,0])
    # counts indexed: with AF, with AFL, with either, with both
    for r in records:
        af, afl = int(r['af_code_present']), int(r['afl_code_present'])
        if not af and not afl:
            continue
        for code in set(r['dx_codes'].split('|')) & set(mapping) - {AF, AFL}:
            rec = co[code]
            rec[0] += af; rec[1] += afl; rec[2] += 1; rec[3] += af and afl
    all_rows=[]; candidate=[]
    for code in sorted(set(mapping)-{AF,AFL},key=lambda x:(len(x),x)):
        rec=co[code]
        v=dict(code=code,description=mapping[code]['name'],rhythm_scope=mapping[code]['rhythm_scope'],
               with_AF_code=rec[0],with_AFL_code=rec[1],with_either_code=rec[2],with_both_codes=rec[3],
               mapping_source_row=mapping[code]['source_row'])
        all_rows.append(v)
        if v['rhythm_scope'] in ('SOURCE_EXPLICIT_RHYTHM','DESCRIPTION_KEYWORD_CANDIDATE'):
            candidate.append(v)
    return all_rows,candidate


def batch_tables(records):
    rows=[]
    for level,field in [('first_level','batch_1'),('second_level','batch_2')]:
        groups = defaultdict(list)
        for r in records:
            key=(r['batch_1'],) if level=='first_level' else (r['batch_1'],r['batch_2'])
            groups[key].append(r)
        for key,recs in sorted(groups.items()):
            row=dict(level=level,batch_1=key[0],batch_2=key[1] if len(key)>1 else 'ALL',**metric_counts(recs))
            rows.append(row)
    blocks=defaultdict(list)
    for r in records: blocks[r['record_id_block_1000']].append(r)
    by_id = [dict(record_id_block_1000=key,**metric_counts(recs)) for key,recs in sorted(blocks.items())]
    return rows,by_id


def duplicate_pairs(duplicates, rec_by_id):
    groups=defaultdict(set)
    for d in duplicates:
        if d.get('dataset')!='lsas' or d.get('variant')!='raw':
            continue
        rid=d['record_id'].replace('\\','/')
        if rid not in rec_by_id:
            raise RuntimeError('DUPLICATE_REF_UNKNOWN_RECORD ' + rid)
        groups[d['group_sha256']].add(rid)
    rows=[]; summary=[]
    for digest in sorted(groups):
        rids=sorted(groups[digest]); n=len(rids)
        if n<2:
            # A T01 cross-dataset duplicate might have only one LSAS member.
            summary.append(dict(group_sha256=digest,lsas_record_count=n,pair_count=0,
                                status_difference_pairs=0,group_scope='CROSS_DATASET_OR_SINGLE'))
            continue
        delta=0; count=0
        for a,b in itertools.combinations(rids,2):
            ra,rb=rec_by_id[a],rec_by_id[b]
            mismatch = int((ra['af_code_present'],ra['afl_code_present']) !=
                           (rb['af_code_present'],rb['afl_code_present']))
            delta+=mismatch; count+=1
            rows.append(dict(group_sha256=digest,group_size=n,record_id_1=a,record_id_2=b,
                             dx_1=ra['dx_codes'],dx_2=rb['dx_codes'],
                             category_v2_1=ra['category_v2'],category_v2_2=rb['category_v2'],
                             category_t01_1=ra['category_t01'],category_t01_2=rb['category_t01'],
                             age_1=ra['age'],age_2=rb['age'],sex_1=ra['sex'],sex_2=rb['sex'],
                             af_1=ra['af_code_present'],af_2=rb['af_code_present'],
                             afl_1=ra['afl_code_present'],afl_2=rb['afl_code_present'],
                             af_afl_status_differs=mismatch))
        summary.append(dict(group_sha256=digest,lsas_record_count=n,pair_count=count,
                            status_difference_pairs=delta,group_scope='WITHIN_LSAS'))
    return rows,summary


def brier_rows(records):
    n=len(records)
    afl=sum(r['category_v2']=='AFL_only' for r in records)
    output=[]
    for p in PGRID:
        val=(afl/n)*(1-2*float(p)) if n else 0
        output.append(dict(dataset='lsas',unit='record',subset='all',N=n,n_AFL_only=afl,p=p,
                           delta_brier=f'{val:.12f}',formula='(n_AFL_only / N) * (1 - 2*p)'))
    return output


def memory_peak_mb():
    """Numerical process peak RSS. On Windows use correctly typed HANDLE (not truncated int)."""
    if os.name=='nt':
        class PMC(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD),
                      ('PeakWorkingSetSize',ctypes.c_size_t),('WorkingSetSize',ctypes.c_size_t),
                      ('QuotaPeakPagedPoolUsage',ctypes.c_size_t),('QuotaPagedPoolUsage',ctypes.c_size_t),
                      ('QuotaPeakNonPagedPoolUsage',ctypes.c_size_t),('QuotaNonPagedPoolUsage',ctypes.c_size_t),
                      ('PagefileUsage',ctypes.c_size_t),('PeakPagefileUsage',ctypes.c_size_t)]
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        psapi=ctypes.WinDLL('psapi',use_last_error=True)
        kernel.GetCurrentProcess.restype=wintypes.HANDLE
        kernel.GetCurrentProcess.argtypes=[]
        psapi.GetProcessMemoryInfo.restype=wintypes.BOOL
        psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(PMC),wintypes.DWORD]
        m=PMC();m.cb=ctypes.sizeof(PMC)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(m),m.cb):
            raise RuntimeError('PEAK_RSS_WINDOWS_API_ERROR ' + str(ctypes.get_last_error()))
        return round(m.PeakWorkingSetSize/1048576,3)
    import resource
    kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(kb/(1048576 if sys.platform=='darwin' else 1024),3)


def atomic_identical(path, blob, fresh=False):
    path = Path(path)
    if path.is_file():
        if sha_file(path)!=sha_bytes(blob):
            raise RuntimeError('OUTPUT_CONFLICT_NO_OVERWRITE='+str(path))
        return 'REUSED'
    if fresh:
        raise RuntimeError('FRESH_MISSING_OUTPUT='+str(path))
    path.parent.mkdir(parents=True,exist_ok=True)
    try:
        with path.open('xb') as f:f.write(blob)
    except FileExistsError:
        if sha_file(path)!=sha_bytes(blob):
            raise RuntimeError('OUTPUT_CONFLICT_NO_OVERWRITE='+str(path))
        return 'REUSED'
    return 'CREATED'


def report_lines(project_root, t01_hash, input_count, mapping_path, rhythm_col, stats,
                 duplicates, count_checks, t_elapsed, ram, context_file):
    return '\n'.join([
        '# EXECUTOR REPORT | NCHU_5090_A03-T02','',
        '## Scope and provenance','',
        '- Objective: LSAS label v2 re-classification and G0 evidence counts only.',
        '- Inputs verified before T02: outputs/T01/MANIFEST.sha256; '+str(input_count)+' CSV file SHA-256 values.',
        '- T01 manifest SHA-256: `'+t01_hash+'`.',
        '- LSAS mapping: `'+str(mapping_path.relative_to(project_root.parent)).replace('\\','/')+'`.',
        '- Rhythm-type indicator column from source: `'+(rhythm_col or 'NOT_REPORTED')+'`.',
        '- When a source rhythm indicator is absent, rhythm-candidate table uses description keyword matching only; '
        'the full mapped-code co-coding table retains all codes and counts.',
        '- Director assessment context file: '+context_file+'.',
        '- Frozen T01 artifacts and raw recordings: read-only; no writes attempted.',
        '- No splits, models, code-meaning lookup, thresholds, data exclusion, or scientific interpretation.','',
        '## Record counts and technical checks','',
        '- N_total: '+str(stats['N']),
        '- AF_code_present: '+str(stats['AF_code_present'])+' (Director comparison: 1780).',
        '- AFL_code_present: '+str(stats['AFL_code_present'])+' (Director comparison: 8060).',
        '- v2 AF_only: '+str(stats['AF_only'])+'; AFL_only: '+str(stats['AFL_only'])+
        '; AF_and_AFL: '+str(stats['AF_and_AFL'])+'; neither: '+str(stats['neither'])+
        '; unreadable: '+str(stats['unreadable'])+'.',
        '- All five categories sum to N: '+str(sum(stats[x] for x in CATS)==stats['N']).upper()+'.',
        '- Expected count checks: '+json.dumps(count_checks,sort_keys=True)+'.',
        '- Unmapped-code records: '+str(stats['unmapped_present'])+'.',
        '- Within-LSAS exact-duplicate groups (>=2 records): '+str(duplicates['groups'])+'.',
        '- Duplicate pair rows: '+str(duplicates['pairs'])+'.',
        '- Duplicate pair AF/AFL-status differences: '+str(duplicates['different'])+'.','',
        '## Output evidence','',
        '- `outputs/T02/lsas_labels_v2.csv` contains all records and T01/v2 categories.',
        '- `counts_lsas_v2_vs_t01.csv`, `category_transitions.csv` preserve old/new count comparisons.',
        '- `unmapped_code_inventory.csv`, `co_coding_all_mapped.csv`, `co_coding_rhythm_candidates.csv` '
        'contain source-code co-occurrence evidence.',
        '- `distribution_by_batch.csv`, `distribution_by_id_block_1000.csv` contain distribution counts.',
        '- `duplicate_pairs_lsas.csv`, `duplicate_group_summary.csv`, `delta_brier_lsas_v2.csv` contain requested tables.',
        '- `source_mapping_code_inventory.csv` preserves every original mapping CSV row and line '+
        'number in `source_row` JSON, including repeated codes and inconsistent descriptors.',
        '- Mapping code duplicates are retained by code membership; no description is selected as '+
        'authoritative. Conflicting rhythm scopes are flagged and omitted from the candidate-only '+
        'co-coding view; all mapped codes remain in `co_coding_all_mapped.csv`.',
        '- All output CSVs are covered by `outputs/T02/MANIFEST.sha256`.','',
        '## Measurement (first execution)','',
        '- Script: `src/t02_lsas_reclass.py`.',
        '- Runtime (s): '+f'{t_elapsed:.3f}'+'.',
        '- Peak RSS (MB, decimal): '+f'{ram*1048576/1000000:.3f}'+'.',
        '- Peak RSS (MiB, binary): '+f'{ram:.3f}'+'.',
        '- Environment: Python '+sys.version.split()[0]+', OS '+platform.platform()+'.',
        '- Script SHA-256: `'+sha_file(Path(__file__))+'`.','',
        '## Gate','',
        '- Source counts are not adjusted to match the Director targets.',
        '- Technical count comparison: '+('PASS' if all(count_checks.values()) else 'DIFFERENCE_REPORTED')+'.',
        '- Director G0 approval: NOT_PERFORMED.','',
    ])


def audit(root, fresh=False):
    start=time.perf_counter()
    root, raw, cfg = audit_root(root)
    t01 = root / 'outputs/T01'
    manifest_hash,num_files=verify_manifest(t01,EXPECTED_T01_MANIFEST,
                  required=['lsas_labels.csv','signals_lsas.csv','duplicate_groups.csv','label_dictionary.csv'])
    print('T01_MANIFEST_VERIFY_PASS sha256='+manifest_hash+' files='+str(num_files),flush=True)
    label_dict=load_csv(t01/'label_dictionary.csv',('dataset','code','source_file'))
    mapping_path=select_mapping(raw,label_dict)
    mapping,rhythm_col=parse_mapping(mapping_path)
    conflict_codes=sum(row['mapping_inconsistent'] for row in mapping.values())
    duplicate_codes=sum(row['mapping_row_count'] > 1 for row in mapping.values())
    print('LSAS_MAPPING_READ code_count='+str(len(mapping))+' duplicate_codes='+str(duplicate_codes)+
          ' inconsistent_codes='+str(conflict_codes)+' source='+str(mapping_path),flush=True)
    old_records=unique_by_id(load_csv(t01/'lsas_labels.csv',('record_id','source_header','category','age','sex','all_rhythm_codes')), 'lsas_labels')
    signals=unique_by_id(load_csv(t01/'signals_lsas.csv',('record_id','variant','status','n_leads','error')), 'signals_lsas')
    if len(old_records)!=len(signals) or set(old_records)!=set(signals):
        raise RuntimeError('LSAS_T01_LABEL_SIGNAL_JOIN_MISMATCH')
    old_duplicate=load_csv(t01/'duplicate_groups.csv',('dataset','record_id','group_sha256','variant'))
    records=[]
    for rid in sorted(old_records):
        old=old_records[rid]
        rel=old['source_header'].replace('\\','/')
        if Path(rel).is_absolute() or '..' in Path(rel).parts or ':' in rel:
            raise RuntimeError('LSAS_UNSAFE_HEADER_REF='+rid)
        path=(raw/rel).resolve()
        if not path.is_relative_to(raw) or not path.is_file():
            raise RuntimeError('LSAS_HEADER_MISSING='+rid)
        if path.with_suffix('').relative_to(raw).as_posix()!=rid:
            raise RuntimeError('LSAS_HEADER_RECORD_ID_MISMATCH='+rid)
        rec=derive_record(rid,old,signals[rid],read_header(path),set(mapping))
        records.append(rec)
        if len(records)%10000==0:
            print(f'T02_RECORD_PROGRESS={len(records)}/{len(old_records)}',flush=True)
    all_counts=metric_counts(records)
    if sum(all_counts[x] for x in CATS)!=len(records):
        raise RuntimeError('T02_CATEGORY_SUM_MISMATCH')
    checks={'N_45152':len(records)==EXPECTED_N,
            'AF_1780':all_counts['AF_code_present']==EXPECTED_AF,
            'AFL_8060':all_counts['AFL_code_present']==EXPECTED_AFL}
    print('T02_COUNT_CHECK '+json.dumps(checks,sort_keys=True)+' counts='+json.dumps(all_counts,sort_keys=True),flush=True)
    counts,transitions=count_age_tables(records)
    if sum(x['N'] for x in counts if x['age_subset']!='all')!=len(records):
        raise RuntimeError('T02_AGE_BUCKET_SUM_MISMATCH')
    unmapped=unmapped_inventory(records)
    all_co, candidate_co=co_coding_tables(records,mapping)
    batch,blocks=batch_tables(records)
    pairs,dupes=duplicate_pairs(old_duplicate,{r['record_id']:r for r in records})
    nrdupes=sum(r['group_scope']=='WITHIN_LSAS' for r in dupes)
    dstat={'groups':nrdupes,'pairs':len(pairs),'different':sum(int(r['af_afl_status_differs']) for r in pairs)}
    print('T02_DUPLICATE_GROUPS='+str(nrdupes)+' expected_87= '+str(nrdupes==87),flush=True)
    outputs={
      'lsas_labels_v2.csv': (['record_id','source_header','dx_codes','dx_status','invalid_dx_tokens','unmapped_codes',
        'has_unmapped_codes','af_code_present','afl_code_present','category_t01','category_v2','category_changed',
        'age','age_status','sex','signal_status','signal_n_leads','signal_error','header_t01_dx_disagreement',
        'batch_1','batch_2','record_id_block_1000','record_id_numeric'],records),
      'counts_lsas_v2_vs_t01.csv': (['analysis_unit','age_subset','N']+
        [f'v2_{k}' for k in CATS]+['v2_AF_code_present','v2_AFL_code_present','v2_unmapped_present']+
        [f't01_{k}' for k in CATS],counts),
      'category_transitions.csv': (['age_subset','category_t01','category_v2','N'],transitions),
      'unmapped_code_inventory.csv': (['unmapped_code','record_count','with_AF_code','with_AFL_code','with_both_codes'],unmapped),
      'co_coding_all_mapped.csv': (['code','description','rhythm_scope','with_AF_code','with_AFL_code','with_either_code','with_both_codes','mapping_source_row'],all_co),
      'co_coding_rhythm_candidates.csv': (['code','description','rhythm_scope','with_AF_code','with_AFL_code','with_either_code','with_both_codes','mapping_source_row'],candidate_co),
      'distribution_by_batch.csv': (['level','batch_1','batch_2','N']+list(CATS)+['AF_code_present','AFL_code_present','unmapped_present'],batch),
      'distribution_by_id_block_1000.csv': (['record_id_block_1000','N']+list(CATS)+['AF_code_present','AFL_code_present','unmapped_present'],blocks),
      'duplicate_pairs_lsas.csv': (['group_sha256','group_size','record_id_1','record_id_2','dx_1','dx_2','category_v2_1','category_v2_2',
        'category_t01_1','category_t01_2','age_1','age_2','sex_1','sex_2','af_1','af_2','afl_1','afl_2','af_afl_status_differs'],pairs),
      'duplicate_group_summary.csv': (['group_sha256','lsas_record_count','pair_count','status_difference_pairs','group_scope'],dupes),
      'delta_brier_lsas_v2.csv': (['dataset','unit','subset','N','n_AFL_only','p','delta_brier','formula'],brier_rows(records)),
      'source_mapping_code_inventory.csv': (['code','name','rhythm_scope','mapping_row_count',
          'mapping_distinct_row_count','mapping_inconsistent','source_row'],
          [mapping[k] for k in sorted(mapping,key=lambda x:(len(x),x))]),
    }
    # Byte-level deterministic output generation, no differing files ever overwritten.
    t02=root/'outputs/T02'
    if not fresh:t02.mkdir(parents=True,exist_ok=True)
    if not t02.is_dir():raise RuntimeError('FRESH_OUTPUT_DIRECTORY_MISSING')
    expected_files={}
    for name,(cols,rows) in sorted(outputs.items()):
        blob=csv_blob(cols,rows)
        expected_files[name]=sha_bytes(blob)
        result=atomic_identical(t02/name,blob,fresh)
        print('T02_OUTPUT_'+result+'='+name+' rows='+str(len(rows)),flush=True)
    manifest=''.join(f'{expected_files[name]}  {name}\n' for name in sorted(expected_files)).encode('ascii')
    atomic_identical(t02/'MANIFEST.sha256',manifest,fresh)
    check_sha,check_num=verify_manifest(t02,sha_bytes(manifest),list(outputs))
    print(f'T02_MANIFEST_VERIFY_PASS files={check_num} sha256={check_sha}',flush=True)
    elapsed=time.perf_counter()-start
    rss=memory_peak_mb()
    print('T02_PER_SCRIPT runtime_s='+f'{elapsed:.3f}'+' peak_rss_mb='+f'{rss*1048576/1000000:.3f}'+' peak_rss_mib='+f'{rss:.3f}',flush=True)
    assessment=root/'reports/NCHU_5090_A03-G0_DIRECTOR_ASSESSMENT_T01_20261120.md'
    assessment_state='PRESENT_READ_FOR_CONTEXT_ONLY sha256='+sha_file(assessment) if assessment.is_file() else 'NOT_PROVIDED_CONTEXT_ONLY'
    if not fresh:
        rep=root/'reports/NCHU_5090_A03-T02_REPORT.md'
        text=report_lines(root,manifest_hash,num_files,mapping_path,rhythm_col,all_counts,dstat,
                          checks,elapsed,rss,assessment_state)
        if rep.exists():
            existing=rep.read_text(encoding='utf-8-sig')
            if '# EXECUTOR REPORT | NCHU_5090_A03-T02' not in existing or manifest_hash not in existing:
                raise RuntimeError('EXISTING_T02_REPORT_CONTEXT_CONFLICT')
            result='PRESERVED'  # Runtime/RSS first-run evidence must not be overwritten on resume.
        else:
            result=atomic_identical(rep,(text+'\n').encode('utf-8'),False)
        print('T02_REPORT_'+result+'='+str(rep),flush=True)
    print('T02_CATEGORY_TOTAL='+str(len(records))+' '+' '.join(k+'='+str(all_counts[k]) for k in CATS),flush=True)
    print('T02_AF_AFL_COUNT_CHECK='+('PASS' if all(checks.values()) else 'DIFFERENCE_REPORTED'),flush=True)
    if not all(checks.values()):
        print('T02_TASK_FAIL reason=EXPECTED_COUNTS_DIFFER (no automatic adjustments)',flush=True)
        return 4
    print('T02_TASK_PASS' if not fresh else 'T02_FRESH_DETERMINISM_PASS',flush=True)
    return 0


def main():
    p=argparse.ArgumentParser(description='T02 read-only LSAS reclassification')
    p.add_argument('--project-root',required=True)
    p.add_argument('--fresh',action='store_true',help='Recompute all CSV bytes from sources; compare without writing')
    p.add_argument('--verify-inputs-only',action='store_true',help='Verify project identity and every T01 manifest SHA-256, then exit')
    args=p.parse_args()
    print('PROJECT_ID='+PROJECT+' TASK_ID='+TASK+' MODE='+('FRESH' if args.fresh else 'RUN'),flush=True)
    print('PYTHON='+sys.version.split()[0]+' OS='+platform.platform(),flush=True)
    try:
        if args.verify_inputs_only:
            root, raw, cfg = audit_root(args.project_root)
            digest,n=verify_manifest(root/'outputs/T01', EXPECTED_T01_MANIFEST,
                 required=['lsas_labels.csv','signals_lsas.csv','duplicate_groups.csv','label_dictionary.csv'])
            print(f'T02_INPUT_PREFLIGHT_PASS t01_manifest_sha256={digest} files={n} raw_found={raw.is_dir()}',flush=True)
            return 0
        return audit(args.project_root,args.fresh)
    except Exception as exc:
        print('T02_TASK_FAIL reason='+type(exc).__name__+': '+str(exc),file=sys.stderr,flush=True)
        return 2

if __name__=='__main__':
    raise SystemExit(main())
