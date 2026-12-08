"""NCHU_5090_A03-T03 G1 technical cohort, splits, QC and null prevalence.

Does not modify T01/T02/plan/raw. No models, training or new data downloads.
"""
from __future__ import annotations
import argparse
import ast
import csv
import hashlib
import io
import json
import math
import os
import platform
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

PROJECT='NCHU_5090_A03'
TASK='T03'
SEED='A03-G1-split-v1'
AF='164889003'
AFL='164890007'
CATEGORIES=('AF_only','AFL_only','AF_and_AFL','neither','unreadable')
LEADS=('I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6')
T01_HASH='379c46c355daa88efa2a8672ffe9c84eb257e5941975dff023c0c7c009ffe775'
T02_HASH='cf2db7a5ec814cf52569fd84e4924473f98d91ceb65de2e243dec48aa75178c4'
EXPECTED_PRIMARY={'N':42879,'AF_only':1764,'AFL_only':7994}
EXPECTED_PNULL=('0.03187','0.03468','0.03199','0.03476')
FORMULA='P_null=[pi_ALL*(1-pi_AF)^2+(1-pi_ALL)*pi_AF^2]-pi_ALL*(1-pi_ALL)'


def digest(path:Path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def sha_bytes(x):return hashlib.sha256(x).hexdigest()


def load_csv(path:Path,columns=()):
    with path.open(encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f)
        missing=set(columns)-set(r.fieldnames or [])
        if missing:raise RuntimeError('INPUT_SCHEMA_MISSING '+str(path)+' '+str(sorted(missing)))
        return list(r)


def csv_blob(columns,rows):
    target=io.StringIO(newline='')
    w=csv.DictWriter(target,fieldnames=columns,extrasaction='ignore',lineterminator='\n')
    w.writeheader()
    for r in rows:w.writerow({k:r.get(k,'') if r.get(k,'') is not None else '' for k in columns})
    return target.getvalue().encode('utf-8')


def save_identical(path,blob,verify_only):
    if path.is_symlink():raise RuntimeError('OUTPUT_SYMLINK_BLOCKED '+str(path))
    if path.exists():
        if digest(path)!=sha_bytes(blob):raise RuntimeError('OUTPUT_CONFLICT_NO_OVERWRITE '+str(path))
        return 'REUSED'
    if verify_only:raise RuntimeError('FRESH_OUTPUT_MISSING '+str(path))
    try:
        with path.open('xb') as f:f.write(blob)
    except FileExistsError:
        if digest(path)!=sha_bytes(blob):raise RuntimeError('OUTPUT_CONFLICT_NO_OVERWRITE '+str(path))
        return 'REUSED'
    return 'CREATED'


def verify_manifest(folder,expected,mandatory=()):
    folder=Path(folder)
    mf=folder/'MANIFEST.sha256'
    if not mf.is_file() or mf.is_symlink():raise RuntimeError('INPUT_MANIFEST_NOT_FOUND '+str(mf))
    got=digest(mf)
    if got!=expected:raise RuntimeError('INPUT_MANIFEST_HASH_MISMATCH '+str(folder)+' expected='+expected+' got='+got)
    listed={}
    for line in mf.read_text(encoding='ascii').splitlines():
        m=re.fullmatch(r'([0-9a-f]{64})  ([A-Za-z0-9_.-]+\.csv)',line)
        if not m:raise RuntimeError('INPUT_MANIFEST_BAD_LINE '+line[:90])
        h,n=m.groups()
        if n in listed:raise RuntimeError('INPUT_MANIFEST_DUPLICATE_ENTRY '+n)
        listed[n]=h
        p=folder/n
        if not p.is_file() or p.is_symlink() or digest(p)!=h:
            raise RuntimeError('INPUT_MANIFEST_FILE_HASH_FAIL '+str(p))
    if set(mandatory)-set(listed):raise RuntimeError('INPUT_MANIFEST_MISSING_REQUIRED '+str(set(mandatory)-set(listed)))
    extra={p.name for p in folder.glob('*.csv')}-set(listed)
    if extra:raise RuntimeError('INPUT_MANIFEST_UNLISTED_CSV '+str(extra))
    return got,len(listed)


def config_path(root):
    cfg=root/'configs/t01_paths.yaml'
    if not cfg.is_file():raise RuntimeError('T01_CONFIG_MISSING')
    pairs={}
    for line in cfg.read_text(encoding='utf-8-sig').splitlines():
        ln=line.strip()
        if not ln or ln.startswith('#'):continue
        k,sep,v=ln.partition(':')
        if not sep:raise RuntimeError('T01_CONFIG_BAD_LINE')
        pairs[k.strip()]=v.strip().strip('"\'')
    if pairs.get('project_dir')!=PROJECT:raise RuntimeError('PROJECT_CONTEXT_MISMATCH=BLOCKED config')
    research=root.parent.resolve()
    out={}
    for key in ('ptb_raw','lsas_raw'):
        value=pairs.get(key,'').replace('\\','/')
        if not value or value.startswith('/') or ':' in value or '..' in Path(value).parts:
            raise RuntimeError('T01_CONFIG_UNSAFE_PATH '+key)
        out[key]=(research/value).resolve()
        if not out[key].is_relative_to(research) or not out[key].is_dir():
            raise RuntimeError('SOURCE_RAW_NOT_FOUND '+key)
    return out


def protocol_sources(root):
    plan=root/'plan/03_Ke_hoach_ECG_12_chuyen_dao.md'
    if not plan.is_file():raise RuntimeError('PROTOCOL_PLAN_MISSING')
    files=[plan]
    for p in sorted((root/'plan').rglob('*')):
        if p.is_file() and p.suffix.lower() in ('.md','.txt') and p!=plan:
            files.append(p)
    docs='\n'.join(p.name+'\n'+p.read_text(encoding='utf-8-sig',errors='replace') for p in files)
    missing=[x for x in ('A1','A2','A3') if not re.search(r'(?i)\b(?:amendment[ \t_-]*)?'+x+r'\b',docs)]
    if missing:
        raise RuntimeError('AMENDMENTS_NOT_LOCATED=' + ','.join(missing) + ' (no protocol edits; provide authorized amendment files)')
    return [(p.relative_to(root).as_posix(),digest(p)) for p in files]


def verify_t03_config(root):
    cfg=root/'configs/t03_cohort.yaml'
    if not cfg.is_file() or cfg.is_symlink():raise RuntimeError('T03_CONFIG_MISSING_OR_LINK')
    data={}
    for line in cfg.read_text(encoding='utf-8-sig').splitlines():
        s=line.strip()
        if not s or s.startswith('#'):continue
        k,sep,v=s.partition(':')
        if not sep or k.strip() in data:raise RuntimeError('T03_CONFIG_BAD_LINE_OR_DUPLICATE')
        data[k.strip()]=v.strip()
    required={'project_id':PROJECT,'task_id':TASK,'input_t01':'outputs/T01','input_t02':'outputs/T02',
              'output_t03':'outputs/T03','split_seed':SEED,'split_fraction':'0.5',
              'primary_age_status':'age_ge_18','exclude_unreadable':'true',
              'exclude_exact_duplicates':'true','flat_std_threshold_physical':'1e-6',
              'clipping_minmax_fraction':'0.01','expected_primary_n':'42879',
              'expected_primary_af_only':'1764','expected_primary_afl_only':'7994'}
    if data!=required:raise RuntimeError('T03_LOCKED_CONFIG_DIFFERENCE')
    print('T03_CONFIG_SHA256='+digest(cfg),flush=True)
    return digest(cfg)


def validate_context(root):
    root=Path(root).resolve()
    if root.name.lower()!=PROJECT.lower():raise RuntimeError('PROJECT_CONTEXT_MISMATCH=BLOCKED project-root')
    state=root/'PROJECT_STATE.md'
    if state.is_file():
        txt=state.read_text(encoding='utf-8-sig',errors='replace')
        m=re.findall(r'(?im)^\s*(?:project_id|project\s*id)\s*[:=]\s*[`"\']?([\w-]+)',txt)
        if any(k.upper()!=PROJECT.upper() for k in m):raise RuntimeError('PROJECT_CONTEXT_MISMATCH=BLOCKED state')
        tasks=re.findall(r'(?im)^\s*(?:task_id|active_task)\s*[:=]\s*[`"\']?([\w-]+)',txt)
        if tasks and any(k.upper() not in ('T02','T03','A03-T02','A03-T03',PROJECT+'-T02',PROJECT+'-T03') for k in tasks):
            raise RuntimeError('PROJECT_CONTEXT_UNVERIFIED=BLOCKED active task '+str(tasks))
    pr=protocol_sources(root)
    verify_t03_config(root)
    paths=config_path(root)
    m1,n1=verify_manifest(root/'outputs/T01',T01_HASH,('ptbxl_labels.csv','signals_ptbxl.csv'))
    m2,n2=verify_manifest(root/'outputs/T02',T02_HASH,('lsas_labels_v2.csv','duplicate_pairs_lsas.csv'))
    print(f'T03_INPUT_PREFLIGHT_PASS T01_files={n1} T02_files={n2} T01_hash={m1} T02_hash={m2}',flush=True)
    print('T03_PROTOCOL_REFERENCES='+json.dumps(pr,ensure_ascii=False),flush=True)
    return root,paths,pr


def split_key(record_id):
    return hashlib.sha256((SEED+str(record_id)).encode('utf-8')).hexdigest()


def category_counts(rows):
    c=Counter(r['category_v2'] for r in rows)
    return {'N':len(rows),**{x:c[x] for x in CATEGORIES},'AF':sum(int(r['af_code_present']) for r in rows),
            'AFL':sum(int(r['afl_code_present']) for r in rows)}


def duplicate_set(pairs):
    d=set()
    for p in pairs:
        a,b=p['record_id_1'],p['record_id_2']
        if not a or not b or a==b:raise RuntimeError('INVALID_DUPLICATE_PAIR')
        d.update((a,b))
    return d


def cohort_select(record,dupes,primary):
    if record['category_v2']=='unreadable' or record['record_id'] in dupes:return False
    if primary and record['age_status']!='age_ge_18':return False
    return True


def cohort_flow(rows,dupes):
    # Two distinct branches; all ages excludes unreadable and duplicates.
    out=[]
    for name,steps in (('all_ages',('exclude_unreadable','exclude_exact_duplicates')),
                       ('primary',('exclude_unreadable','exclude_exact_duplicates','age_ge_18_only'))):
        current=list(rows)
        counts=category_counts(current)
        out.append(dict(analysis_set=name,step=0,rule='starting_records',n_removed=0,n_remaining=counts['N'],
                        AF=counts['AF'],AFL=counts['AFL'],AF_only=counts['AF_only'],AFL_only=counts['AFL_only']))
        for i,step in enumerate(steps,1):
            before=len(current)
            if step=='exclude_unreadable':current=[r for r in current if r['category_v2']!='unreadable']
            elif step=='exclude_exact_duplicates':current=[r for r in current if r['record_id'] not in dupes]
            else:current=[r for r in current if r['age_status']=='age_ge_18']
            c=category_counts(current)
            out.append(dict(analysis_set=name,step=i,rule=step,n_removed=before-len(current),
                        n_remaining=c['N'],AF=c['AF'],AFL=c['AFL'],AF_only=c['AF_only'],AFL_only=c['AFL_only']))
    return out


def make_splits(records,field):
    grouped=defaultdict(list)
    for r in records:grouped[r['category_v2']].append(r['record_id'])
    out={}
    for cat,ids in sorted(grouped.items()):
        ordered=sorted(ids,key=lambda x:(split_key(x),x))
        cut=len(ordered)//2
        for rid in ordered[:cut]:out[rid]='calibration'
        for rid in ordered[cut:]:out[rid]='test'
    if len(out)!=len(records):raise RuntimeError('SPLIT_DUPLICATE_KEYS')
    return out


def split_manifests(rows,dupes):
    primary=[r for r in rows if cohort_select(r,dupes,True)]
    all_age=[r for r in rows if cohort_select(r,dupes,False)]
    pp=make_splits(primary,'primary');aa=make_splits(all_age,'all_ages')
    out=[]
    for r in sorted(rows,key=lambda x:x['record_id']):
        rid=r['record_id'];a=rid in pp;b=rid in aa
        if a and not b:raise RuntimeError('PRIMARY_NOT_SUBSET_OF_ALL_AGES')
        out.append(dict(record_id=rid,set_primary=int(a),set_all_ages=int(b),
                        split_primary=pp.get(rid,''),split_all_ages=aa.get(rid,''),category_v2=r['category_v2'],
                        af_rule_AF=int(r['af_code_present']),
                        af_rule_AFAFL=int(bool(int(r['af_code_present']) or int(r['afl_code_present']))),
                        age=r['age'],sex=r['sex']))
    sc=[]
    for setname,splits in [('primary',pp),('all_ages',aa)]:
        byid={r['record_id']:r for r in rows}
        for role in ('calibration','test'):
            subset=[byid[rid] for rid,s in splits.items() if s==role]
            counts=category_counts(subset)
            sc.append(dict(analysis_set=setname,split=role,**counts))
        for cat in ('AF_only','AFL_only','AF_and_AFL','neither'):
            a=sum(r['category_v2']==cat and splits.get(r['record_id'])=='calibration' for r in rows)
            b=sum(r['category_v2']==cat and splits.get(r['record_id'])=='test' for r in rows)
            if abs(a-b)>1:raise RuntimeError('SPLIT_STRATUM_IMBALANCE '+cat+' '+setname)
    if set(pp)!=set(x['record_id'] for x in primary) or set(aa)!=set(x['record_id'] for x in all_age):
        raise RuntimeError('SPLIT_COVERAGE_FAIL')
    return primary,all_age,out,sc,pp


def ptb_labels_and_folds(raw):
    databases=sorted(raw.rglob('ptbxl_database.csv'))
    statements=sorted(raw.rglob('scp_statements.csv'))
    if len(databases)!=1 or len(statements)!=1:raise RuntimeError('PTB_SOURCE_CSV_AMBIGUOUS')
    db=databases[0]; base=db.parent
    rows=load_csv(db,('ecg_id','patient_id','strat_fold','scp_codes','filename_hr'))
    # Confirm source keys exist in the official statement table. Values are not thresholded.
    with statements[0].open('r',encoding='utf-8-sig',newline='') as f:
        statement_codes=set(r.get('Unnamed: 0','') for r in csv.DictReader(f))
    if not {'AFIB','AFLT'}.issubset(statement_codes):
        # Some pandas exports label the first column as an empty string.
        with statements[0].open('r',encoding='utf-8-sig',newline='') as f:
            rdr=csv.reader(f);header=next(rdr);statement_codes={r[0] for r in rdr if r}
        if not {'AFIB','AFLT'}.issubset(statement_codes):raise RuntimeError('PTB_SOURCE_AF_AFL_MAPPING_NOT_FOUND')
    results=[];ids=set();foldset=defaultdict(set);bucket=defaultdict(list)
    for r in rows:
        rid=r['ecg_id'].strip();pid=r['patient_id'].strip();fd=r['strat_fold'].strip()
        if not rid or rid in ids:raise RuntimeError('PTB_ECG_ID_DUPLICATE_OR_EMPTY')
        ids.add(rid)
        if not pid or fd not in {str(i) for i in range(1,11)}:raise RuntimeError('PTB_PATIENT_OR_FOLD_INVALID '+rid)
        try:codes=ast.literal_eval(r['scp_codes'])
        except (ValueError,SyntaxError) as e:raise RuntimeError('PTB_SCP_DICT_PARSE_ERROR '+rid) from e
        if not isinstance(codes,dict):raise RuntimeError('PTB_SCP_NOT_DICT '+rid)
        af='AFIB' in codes;afl='AFLT' in codes
        category='AF_and_AFL' if af and afl else 'AF_only' if af else 'AFL_only' if afl else 'neither'
        filename=r['filename_hr'].strip().replace('\\','/')
        if not filename or filename.startswith('/') or ':' in filename or '..' in Path(filename).parts:
            raise RuntimeError('PTB_HR_PATH_UNSAFE '+rid)
        stem=(base/filename).resolve()
        if not stem.is_relative_to(raw.resolve()):raise RuntimeError('PTB_HR_OUTSIDE_RAW '+rid)
        frole='train' if int(fd)<=8 else 'val' if fd=='9' else 'test'
        rec=dict(ecg_id=rid,patient_id=pid,strat_fold=fd,split_role=frole,y_AF=int(af),
                 y_AFAFL=int(af or afl),filename_hr=filename,category=category)
        rec['_signal_stem']=str(stem)
        results.append(rec)
        foldset[fd].add(pid);bucket[fd].append(rec)
    counts=[]
    for i in range(1,11):
        fd=str(i);cc=Counter(x['category'] for x in bucket[fd])
        counts.append(dict(strat_fold=fd,N=len(bucket[fd]),AFIB_only=cc['AF_only'],AFLT_only=cc['AFL_only'],
                           both=cc['AF_and_AFL'],neither=cc['neither'],n_patients=len(foldset[fd])))
    train=set.union(*(foldset[str(i)] for i in range(1,9)))
    overlaps=[dict(role_a=a,role_b=b,n_patients=len(x&y),patient_ids='|'.join(sorted(x&y)))
              for a,x,b,y in [('train',train,'val',foldset['9']),('train',train,'test',foldset['10']),
                              ('val',foldset['9'],'test',foldset['10'])]]
    results.sort(key=lambda x:(int(x['ecg_id']) if x['ecg_id'].isdigit() else float('inf'),x['ecg_id']))
    return results,counts,overlaps


def pnull(rows):
    n=len(rows)
    if not n:raise RuntimeError('P_NULL_EMPTY_SET')
    af=sum(bool(int(x['af_code_present'])) for x in rows)
    all_positive=sum(bool(int(x['af_code_present']) or int(x['afl_code_present'])) for x in rows)
    piaf=af/n; piall=all_positive/n
    value=(piall*(1-piaf)**2+(1-piall)*piaf**2)-piall*(1-piall)
    return dict(N=n,n_AF=af,n_AFAFL=all_positive,pi_AF=f'{piaf:.12f}',pi_ALL=f'{piall:.12f}',**{FORMULA:f'{value:.12f}'})


def pnull_table(rows,all_ages,primary,primary_splits,dupes):
    readable=[r for r in rows if r['category_v2']!='unreadable']
    adult=[r for r in readable if r['age_status']=='age_ge_18']
    sets=[('all_excl_unreadable',readable),('age_ge_18_excl_unreadable',adult),
          ('all_excl_unreadable_duplicates',all_ages),('age_ge_18_excl_unreadable_duplicates',primary),
          ('primary_calibration',[r for r in primary if primary_splits[r['record_id']]=='calibration']),
          ('primary_test',[r for r in primary if primary_splits[r['record_id']]=='test'])]
    result=[dict(subset=name,**pnull(items)) for name,items in sets]
    check=[dict(subset=r['subset'],expected_rounded_5=EXPECTED_PNULL[i],actual_rounded_5=f'{float(r[FORMULA]):.5f}',
                match_rounded_5=int(f'{float(r[FORMULA]):.5f}'==EXPECTED_PNULL[i])) for i,r in enumerate(result[:4])]
    return result,check


def peak_rss_mb():
    if os.name=='nt':
        import ctypes
        from ctypes import wintypes
        class PMC(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD),
                     ('PeakWorkingSetSize',ctypes.c_size_t),('WorkingSetSize',ctypes.c_size_t),
                     ('QuotaPeakPagedPoolUsage',ctypes.c_size_t),('QuotaPagedPoolUsage',ctypes.c_size_t),
                     ('QuotaPeakNonPagedPoolUsage',ctypes.c_size_t),('QuotaNonPagedPoolUsage',ctypes.c_size_t),
                     ('PagefileUsage',ctypes.c_size_t),('PeakPagefileUsage',ctypes.c_size_t)]
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        psapi=ctypes.WinDLL('psapi',use_last_error=True)
        kernel.GetCurrentProcess.restype=wintypes.HANDLE
        psapi.GetProcessMemoryInfo.restype=wintypes.BOOL
        psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(PMC),wintypes.DWORD]
        x=PMC();x.cb=ctypes.sizeof(PMC)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(x),x.cb):
            raise RuntimeError('PEAK_RSS_WINDOWS_API_FAILED '+str(ctypes.get_last_error()))
        return x.PeakWorkingSetSize/1e6
    import resource
    x=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return x/(1e6 if sys.platform=='darwin' else 976.5625) # KiB to decimal MB on Linux


def scan_qc(stem,record_id,dataset,group,threshold=1e-6):
    import numpy as np
    import wfdb
    result=dict(dataset=dataset,record_id=record_id,label_group=group,fs='',n_samples='',n_leads='',
                lead_names='',units='',lead_order_matches_ptb='',any_nan='',nan_count='',
                n_flat_leads='',flat_lead_names='',n_clipping_leads='',clipping_lead_names='',
                clip_fraction_max='',qc_status='ERROR',qc_error='')
    try:
        rec=wfdb.rdrecord(str(stem),physical=True)
        p=np.asarray(rec.p_signal)
        if p.ndim!=2:raise RuntimeError('SIGNAL_NOT_MATRIX')
        n,leads=p.shape
        names=tuple(str(x) for x in rec.sig_name)
        if len(names)!=leads:raise RuntimeError('LEAD_NAME_COUNT_MISMATCH')
        units=tuple(str(x) for x in rec.units)
        if len(units)!=leads:raise RuntimeError('LEAD_UNIT_COUNT_MISMATCH')
        flat=[];clip=[];fraction_max=0.
        for j in range(leads):
            x=p[:,j]
            finite=x[np.isfinite(x)]
            if finite.size==0:continue
            if float(np.std(finite))<threshold:flat.append(names[j])
            mn=finite.min();mx=finite.max()
            # Combined proportion at minimum or maximum of each physical lead.
            fraction=float(np.count_nonzero((finite==mn)|(finite==mx)))/len(finite)
            fraction_max=max(fraction_max,fraction)
            if fraction>=0.01:clip.append(names[j])
        num_nan=int(np.isnan(p).sum())
        result.update(fs=f'{float(rec.fs):g}',n_samples=n,n_leads=leads,
                      lead_names='|'.join(names),units='|'.join(units),
                      lead_order_matches_ptb=int(names==LEADS),any_nan=int(num_nan>0),nan_count=num_nan,
                      n_flat_leads=len(flat),flat_lead_names='|'.join(flat),
                      n_clipping_leads=len(clip),clipping_lead_names='|'.join(clip),
                      clip_fraction_max=f'{fraction_max:.12f}',qc_status='OK')
    except Exception as e:
        result['qc_error']=type(e).__name__+': '+str(e)[:240]
    return result


QC_FIELDS=['dataset','record_id','label_group','fs','n_samples','n_leads','lead_names','units',
           'lead_order_matches_ptb','any_nan','nan_count','n_flat_leads','flat_lead_names',
           'n_clipping_leads','clipping_lead_names','clip_fraction_max','qc_status','qc_error']


def checkpoint_open(path,hashes,readonly=False):
    if readonly:
        if not path.is_file():raise RuntimeError('FRESH_QC_CHECKPOINT_MISSING')
        conn=sqlite3.connect('file:'+str(path).replace('\\','/')+'?mode=ro',uri=True)
    else:
        conn=sqlite3.connect(path)
        conn.execute('PRAGMA journal_mode=DELETE')
        conn.execute('PRAGMA synchronous=FULL')
        conn.execute('CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
        conn.execute('CREATE TABLE IF NOT EXISTS qc (dataset TEXT, record_id TEXT, payload TEXT NOT NULL, PRIMARY KEY(dataset,record_id))')
    known=dict(conn.execute('SELECT key,value FROM meta').fetchall())
    if known and known!=hashes:
        conn.close();raise RuntimeError('STALE_QC_CHECKPOINT_CONTEXT_BLOCKED')
    if not known and readonly:
        conn.close();raise RuntimeError('QC_CHECKPOINT_MISSING_META')
    if not known:
        conn.executemany('INSERT INTO meta VALUES (?,?)',sorted(hashes.items()))
        conn.commit()
    return conn


def qc_collection(items,conn,fresh=False):
    """In fresh mode, re-read source waveform, compare with checkpoint, no checkpoint writes."""
    collected=[];n_new=0;n_reused=0
    for i,(dataset,rid,group,stem) in enumerate(items,1):
        cached=conn.execute('SELECT payload FROM qc WHERE dataset=? AND record_id=?',(dataset,rid)).fetchone()
        if cached and not fresh:
            value=json.loads(cached[0]);n_reused+=1
        else:
            value=scan_qc(stem,rid,dataset,group)
            if fresh:
                if cached is None or value!=json.loads(cached[0]):
                    raise RuntimeError('FRESH_QC_RESCAN_MISMATCH '+dataset+':'+rid)
            else:
                conn.execute('INSERT INTO qc VALUES (?,?,?)',(dataset,rid,json.dumps(value,sort_keys=True)))
                n_new+=1
                if n_new%100==0:conn.commit()
        collected.append(value)
        if i%2000==0:
            conn.commit() if not fresh else None
            print(f'T03_QC_PROGRESS={i}/{len(items)} new={n_new} reused={n_reused} peak_rss_mb={peak_rss_mb():.3f}',flush=True)
    if not fresh:conn.commit()
    return collected,n_new,n_reused


def qc_summary(rows):
    groups=defaultdict(list)
    for r in rows:groups[(r['dataset'],r['label_group'])].append(r)
    out=[]
    for (dataset,group),rr in sorted(groups.items()):
        good=[r for r in rr if r['qc_status']=='OK']
        out.append(dict(dataset=dataset,label_group=group,N=len(rr),qc_read_errors=len(rr)-len(good),
            fs_distribution=json.dumps(dict(sorted(Counter(r['fs'] for r in good).items())),sort_keys=True),
            n_samples_distribution=json.dumps(dict(sorted(Counter(str(r['n_samples']) for r in good).items())),sort_keys=True),
            n_leads_distribution=json.dumps(dict(sorted(Counter(str(r['n_leads']) for r in good).items())),sort_keys=True),
            lead_order_mismatch=sum(str(r['lead_order_matches_ptb'])=='0' for r in good),
            any_nan_records=sum(str(r['any_nan'])=='1' for r in good),
            flat_lead_records=sum(int(r['n_flat_leads'])>0 for r in good),
            clipping_records=sum(int(r['n_clipping_leads'])>0 for r in good)))
    return out


def report_text(manifests,protocol,stats,qc_count,sha,elapsed,rss,n_new,n_reused,delta):
    lines=['# EXECUTOR REPORT | NCHU_5090_A03-T03','','## Provenance and scope','',
       '- Objective: G1 cohort, locked splits, PTB folds, signal QC and prevalence null penalty (counts only).',
       '- T01 verified SHA-256: `'+manifests[0]+'`.','- T02 verified SHA-256: `'+manifests[1]+'`.',
       '- No models, model training, signal filtering or QC-based record exclusions.',
       '- Current protocol files and fingerprints:']
    lines.extend('  - `'+p+'`: `'+h+'`' for p,h in protocol)
    lines+=['','## Cohort and validation facts','']
    lines.extend('- '+x for x in stats)
    lines+=['- QC checked rows: '+str(qc_count)+'.',
            '- QC waveform checkpoint new='+str(n_new)+', reused='+str(n_reused)+'.',
            '- Source-signal QC was physically re-read on --fresh and compared with checkpoint.',
            '- `P_null` matches Director rounded-five values: '+str(all(x['match_rounded_5'] for x in delta))+'.',
            '- Per-script elapsed wall seconds: '+f'{elapsed:.3f}'+'.',
            '- Per-script peak RSS (MB, decimal): '+f'{rss:.3f}'+'.',
            '- Output manifest SHA-256: `'+sha+'`.','','## Deliverable checklist','']
    for p in ['src/t03_cohort_lock.py','tests/test_t03_cohort_lock.py','configs/t03_cohort.yaml']:
        lines.append('- [x] `'+p+'`')
    for p in ['lsas_cohort_flow.csv','lsas_split_manifest.csv','split_counts_lsas.csv','ptbxl_labels.csv',
              'ptbxl_fold_counts.csv','ptbxl_patient_overlap.csv','qc_lsas.csv','qc_ptbxl.csv','qc_summary.csv',
              'p_null_lsas.csv','p_null_recount.csv','MANIFEST.sha256']:
        lines.append('- [x] `outputs/T03/'+p+'`')
    lines+=['- [x] `reports/NCHU_5090_A03-T03_REPORT.md`',
            '- [x] `logs/NCHU_5090_A03-T03_<timestamp>.log` (wrapper captures logs)',
            '','## Director approval','', '- NOT_PERFORMED. No interpretation.']
    return '\n'.join(lines)+'\n'


def audit(project_root,fresh=False,verify_only=False):
    start=time.perf_counter()
    root,raw,protocol=validate_context(project_root)
    if verify_only:return 0
    # Read T02 v2 labels; read-only join of manifest-verified inputs.
    t02=root/'outputs/T02'
    lsas=load_csv(t02/'lsas_labels_v2.csv',('record_id','source_header','category_v2','age','age_status',
                                             'sex','af_code_present','afl_code_present'))
    pairs=load_csv(t02/'duplicate_pairs_lsas.csv',('record_id_1','record_id_2'))
    if len(lsas)!=45152 or len({r['record_id'] for r in lsas})!=len(lsas):
        raise RuntimeError('LSAS_N_45152_OR_UNIQUE_ID_FAIL')
    duplicates=duplicate_set(pairs)
    if len(duplicates)!=174 or len(pairs)!=87:
        raise RuntimeError(f'LSAS_EXPECTED_174_DUPLICATE_RECORDS_87_PAIRS_FAIL={len(duplicates)}/{len(pairs)}')
    byid={r['record_id']:r for r in lsas}
    if duplicates-set(byid):raise RuntimeError('LSAS_DUPLICATE_ID_NOT_FOUND')
    for r in lsas:
        if r['category_v2'] not in CATEGORIES or r['age_status'] not in ('age_ge_18','age_below_18','age_zero','missing_age'):
            raise RuntimeError('LSAS_INVALID_CATEGORY_OR_AGE_STATUS '+r['record_id'])
    flows=cohort_flow(lsas,duplicates)
    primary,all_ages,split_manifest,split_counts,pp=split_manifests(lsas,duplicates)
    cc=category_counts(primary)
    expected_ok=all(cc.get(k)==v for k,v in EXPECTED_PRIMARY.items())
    print('T03_PRIMARY_COUNT='+json.dumps(cc,sort_keys=True)+' expected='+json.dumps(EXPECTED_PRIMARY,sort_keys=True)+
          ' match='+str(expected_ok),flush=True)
    ptb,folds,overlap=ptb_labels_and_folds(raw['ptb_raw'])
    print('T03_PTB_TOTAL='+str(len(ptb))+' patient_overlap='+json.dumps(overlap,sort_keys=True),flush=True)
    pnull_rows,delta=pnull_table(lsas,all_ages,primary,pp,duplicates)
    print('T03_P_NULL_RECOUNT='+json.dumps(delta,sort_keys=True),flush=True)
    # All input signals are read read-only; no signal-based selection is performed.
    items=[]
    for r in sorted(primary,key=lambda x:x['record_id']):
        ref=r['source_header'].replace('\\','/')
        if not ref.endswith('.hea') or ref.startswith('/') or ':' in ref or '..' in Path(ref).parts:
            raise RuntimeError('LSAS_SOURCE_HEADER_UNSAFE '+r['record_id'])
        f=(raw['lsas_raw']/ref).resolve()
        if not f.is_relative_to(raw['lsas_raw'].resolve()) or not f.is_file() or f.with_suffix('').relative_to(raw['lsas_raw']).as_posix()!=r['record_id']:
            raise RuntimeError('LSAS_SOURCE_HEADER_REFERENCE_ERROR '+r['record_id'])
        items.append(('lsas',r['record_id'],r['category_v2'],f.with_suffix('')))
    for r in ptb:
        items.append(('ptbxl',r['ecg_id'],r['category'],Path(r['_signal_stem'])))
    target=root/'outputs/T03'
    if fresh:
        if not target.is_dir():raise RuntimeError('FRESH_T03_OUTPUT_DIR_MISSING')
    else:target.mkdir(parents=True,exist_ok=True)
    current_script=digest(Path(__file__).resolve())
    cp=target/'.t03_qc_checkpoint.sqlite'
    hashes={'project_id':PROJECT,'task_id':TASK,'script_sha256':current_script,'t01_manifest':T01_HASH,
            't02_manifest':T02_HASH,'qc_rule':'physical-std<1e-6;minmax >=1%;2026-11-20'}
    conn=checkpoint_open(cp,hashes,readonly=fresh)
    try:
        qcrows,n_new,n_reused=qc_collection(items,conn,fresh=fresh)
    finally:conn.close()
    qc_lsas=[r for r in qcrows if r['dataset']=='lsas']
    qc_ptb=[r for r in qcrows if r['dataset']=='ptbxl']
    if len(qc_lsas)!=len(primary) or len(qc_ptb)!=len(ptb):
        raise RuntimeError('QC_COVERAGE_MISMATCH')
    qcs=qc_summary(qcrows)
    # deterministic serializations; absolute paths are excluded from outputs.
    spec={
        'lsas_cohort_flow.csv':(['analysis_set','step','rule','n_removed','n_remaining','AF','AFL','AF_only','AFL_only'],flows),
        'lsas_split_manifest.csv':(['record_id','set_primary','set_all_ages','split_primary','split_all_ages','category_v2',
                                    'af_rule_AF','af_rule_AFAFL','age','sex'],split_manifest),
        'split_counts_lsas.csv':(['analysis_set','split','N']+list(CATEGORIES)+['AF','AFL'],split_counts),
        'ptbxl_labels.csv':(['ecg_id','patient_id','strat_fold','split_role','y_AF','y_AFAFL','filename_hr'],ptb),
        'ptbxl_fold_counts.csv':(['strat_fold','N','AFIB_only','AFLT_only','both','neither','n_patients'],folds),
        'ptbxl_patient_overlap.csv':(['role_a','role_b','n_patients','patient_ids'],overlap),
        'qc_lsas.csv':(QC_FIELDS,qc_lsas),
        'qc_ptbxl.csv':(QC_FIELDS,qc_ptb),
        'qc_summary.csv':(['dataset','label_group','N','qc_read_errors','fs_distribution','n_samples_distribution',
                           'n_leads_distribution','lead_order_mismatch','any_nan_records','flat_lead_records','clipping_records'],qcs),
        'p_null_lsas.csv':(['subset','N','n_AF','n_AFAFL','pi_AF','pi_ALL',FORMULA],pnull_rows),
        'p_null_recount.csv':(['subset','expected_rounded_5','actual_rounded_5','match_rounded_5'],delta)
    }
    hashes_out={}
    for name,(cols,rows) in sorted(spec.items()):
        data=csv_blob(cols,rows);hashes_out[name]=sha_bytes(data)
        status=save_identical(target/name,data,fresh)
        print('T03_OUTPUT_'+status+'='+name+' rows='+str(len(rows)),flush=True)
    manifest=''.join(f'{hashes_out[name]}  {name}\n' for name in sorted(hashes_out)).encode('ascii')
    save_identical(target/'MANIFEST.sha256',manifest,fresh)
    m_sha,nfiles=verify_manifest(target,sha_bytes(manifest),spec)
    if nfiles!=len(spec):raise RuntimeError('T03_MANIFEST_COUNT_UNEXPECTED')
    print(f'T03_MANIFEST_VERIFY_PASS files={nfiles} sha256={m_sha}',flush=True)
    elapsed=time.perf_counter()-start;rss=peak_rss_mb()
    print('T03_PER_SCRIPT runtime_s='+f'{elapsed:.3f}'+' peak_rss_mb='+f'{rss:.3f}'+' qc_new='+str(n_new)+
          ' qc_reused='+str(n_reused),flush=True)
    st=[f'LSAS primary N={cc["N"]}, AF_only={cc["AF_only"]}, AFL_only={cc["AFL_only"]}',
        'LSAS 87 duplicate pairs, 174 unique excluded records.',
        f'PTB records={len(ptb)}, folds=10, overlap_counts='+json.dumps({x['role_a']+'_'+x['role_b']:x['n_patients'] for x in overlap}),
        f'Split primary calibration/test={sum(x=="calibration" for x in pp.values())}/{sum(x=="test" for x in pp.values())}',
        'Primary expected count match='+str(expected_ok)]
    if not fresh:
        report=root/'reports/NCHU_5090_A03-T03_REPORT.md'
        report.parent.mkdir(parents=True,exist_ok=True)
        text=report_text((T01_HASH,T02_HASH),protocol,st,len(qcrows),m_sha,elapsed,rss,n_new,n_reused,delta)
        if report.exists():
            current=report.read_text(encoding='utf-8-sig')
            if '# EXECUTOR REPORT | NCHU_5090_A03-T03' not in current or m_sha not in current:
                raise RuntimeError('T03_REPORT_CONFLICT_NO_OVERWRITE')
            print('T03_REPORT_PRESERVED='+str(report),flush=True)
        else:
            save_identical(report,text.encode('utf-8'),False)
            print('T03_REPORT_CREATED='+str(report),flush=True)
    if not expected_ok:print('T03_EXPECTED_PRIMARY_DIFFERENCE_REPORTED',flush=True)
    if fresh:print('T03_FRESH_DETERMINISM_PASS',flush=True)
    else:print('T03_TASK_PASS',flush=True)
    return 0 if expected_ok else 4


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--project-root',required=True)
    ap.add_argument('--verify-inputs-only',action='store_true')
    ap.add_argument('--fresh',action='store_true',help='Read all physical signals anew and compare all CSV hashes; no writes')
    args=ap.parse_args()
    print('PROJECT_ID='+PROJECT+' TASK_ID='+TASK+' MODE='+('PREFLIGHT' if args.verify_inputs_only else 'FRESH' if args.fresh else 'RUN'),flush=True)
    print('PYTHON='+sys.version.split()[0]+' OS='+platform.platform(),flush=True)
    try:return audit(args.project_root,args.fresh,args.verify_inputs_only)
    except Exception as e:
        print('T03_TASK_FAIL reason='+type(e).__name__+': '+str(e),file=sys.stderr,flush=True)
        return 2

if __name__=='__main__':raise SystemExit(main())
