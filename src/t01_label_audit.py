"""A03-T01 B-H. Descriptive label/cohort and unmodified-signal audit; no model."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import platform
import math
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import wfdb

from t01_common import (CATS, TASK, PROJECT, Timer, adult_status, atomic_new, category,
                        check_project, config, csv_bytes, flag_string, number_or_none,
                        parse_scp_dict, parse_dx, peak_rss_mb, print_environment,
                        scalar, sha256_file, write_csv)

LABEL_COLS = ['dataset','record_id','patient_key','age','sex','af_code_present','afl_code_present',
              'af_likelihood','afl_likelihood','strat_fold','all_rhythm_codes','fs','n_samples',
              'n_leads','lead_names','units','category','age_status','flags',
              'fs_lr','n_samples_lr','fs_hr','n_samples_hr','af_codes','afl_codes',
              'source_header','raw_signal_sha256']
SIGNAL_COLS=['dataset','record_id','variant','fs','n_samples','duration_s','n_leads',
             'lead_names','units','nan_count','zero_leads','flat_leads','adc_rail_count',
             'adc_rail_evaluable','signal_sha256','signal_dtype','status','error']
COUNT_COLS=['dataset','analysis_unit','subset','strat_fold','N','AF_only','AFL_only','AF_and_AFL',
            'neither','unreadable']
HASH_COLS=['dataset','record_id','variant','sha256','n_samples','n_leads']


def find_filename(roots, basename, required=True):
    found=[]
    for root in roots:
        found.extend(x for x in root.rglob(basename) if x.is_file())
    found=sorted(set(found))
    if len(found)!=1 and required:
        raise RuntimeError('SOURCE_SCHEMA_ERROR expected unique '+basename+' found='+str(found[:10]))
    return found[0] if len(found)==1 else None


def numeric_bool(value):
    if value is None or pd.isna(value): return False
    return str(value).strip().casefold() in {'1','1.0','true','yes','y'}


def scp_statements(path):
    t=pd.read_csv(path,dtype=str,keep_default_na=False,encoding='utf-8-sig')
    if 'scp_code' in t.columns:
        codes=t['scp_code']
    elif t.columns[0].startswith('Unnamed:') or not t.columns[0].strip():
        codes=t.iloc[:,0]
    else:
        # scp_statements.csv may store SCP codes in a named first column.
        codes=t.iloc[:,0]
    if 'description' not in t.columns or 'rhythm' not in t.columns:
        raise RuntimeError('PTB_SCP_STATEMENTS_MISSING_FIELDS: description/rhythm')
    mapping={}
    for i,r in t.iterrows():
        code=str(codes.iloc[i]).strip()
        if not code or code in mapping:
            raise RuntimeError('PTB_SCP_STATEMENT_DUPLICATE_OR_EMPTY_CODE='+code)
        mapping[code]={k:str(r[k]).strip() for k in t.columns if k != t.columns[0]}
        mapping[code]['description']=str(r['description']).strip()
        mapping[code]['rhythm']=numeric_bool(r['rhythm'])
    af=set(); afl=set(); entries=[]
    for code,vals in sorted(mapping.items()):
        desc=vals['description'].casefold()
        if 'atrial fibrillation' in desc: af.add(code)
        if 'atrial flutter' in desc: afl.add(code)
        if vals['rhythm'] or code in af or code in afl:
            entries.append(dict(dataset='ptbxl',code=code,description=vals['description'],
                                statement_category='rhythm' if vals['rhythm'] else 'non-rhythm',
                                is_af=code in af,is_afl=code in afl,source_file=path.name,
                                exact_mapping_row=json.dumps({k:str(v) for k,v in vals.items()},sort_keys=True)))
    if not af or not afl:
        raise RuntimeError(f'PTB_AF_AFL_NOT_CONFIRMED_IN_SCP_STATEMENTS af={sorted(af)} afl={sorted(afl)}')
    print('PTB_MAPPING_VERIFIED af='+','.join(sorted(af))+' afl='+','.join(sorted(afl)))
    return mapping,af,afl,entries


def normalize_patient_key(v):
    s=str(v).strip() if v is not None else ''
    return '' if s.casefold() in ('','nan','none','na','n/a','unknown','-1') else s


def maybe_int(s):
    try:
        if str(s).strip().endswith('.0'):
            return str(int(float(s)))
    except Exception:
        pass
    return str(s).strip()


def ptb_records(raw):
    p=find_filename([raw],'ptbxl_database.csv')
    t=pd.read_csv(p,dtype=str,keep_default_na=False,encoding='utf-8-sig')
    req={'ecg_id','patient_id','age','sex','scp_codes','strat_fold','filename_lr','filename_hr'}
    if not req.issubset(t.columns):
        raise RuntimeError('PTB_DATABASE_MISSING_COLUMNS='+str(sorted(req-set(t.columns))))
    if t['ecg_id'].duplicated().any():
        raise RuntimeError('PTB_DATABASE_DUPLICATE_ECG_ID')
    mapping_file=find_filename([raw],'scp_statements.csv')
    mapping, af_codes, afl_codes, dictionary=scp_statements(mapping_file)
    # filename_hr and filename_lr are relative to the directory containing ptbxl_database.csv
    root=p.parent
    for _,r in t.sort_values('ecg_id',key=lambda s:s.map(lambda x:int(x) if x.isdigit() else x)).iterrows():
        flags=[]; readable=True; likelihood={}
        try:
            likelihood=parse_scp_dict(r['scp_codes'])
        except Exception as e:
            readable=False; flags.append('SCP_PARSE_ERROR:'+type(e).__name__)
        unknown=sorted(set(likelihood)-set(mapping))
        if unknown:
            flags.append('UNKNOWN_SCP_CODES:'+','.join(unknown))
            readable=False
        rhythm=sorted(c for c in likelihood if c in mapping and mapping[c]['rhythm'])
        present_af=sorted(set(likelihood)&af_codes)
        present_afl=sorted(set(likelihood)&afl_codes)
        if not normalize_patient_key(r['patient_id']):
            flags.append('MISSING_PATIENT_ID')
        age=number_or_none(r['age'])
        if age is None:
            flags.append('MISSING_AGE')
        variant_paths={}
        for v,col in [('lr','filename_lr'),('hr','filename_hr')]:
            rel=str(r[col]).strip().replace('\\','/')
            if not rel or rel.startswith('/') or '..' in Path(rel).parts or ':' in rel:
                raise RuntimeError('PTB_UNSAFE_WFDB_RECORD_PATH record='+str(r['ecg_id']))
            stem=(root/rel).resolve()
            if not stem.is_relative_to(raw.resolve()):
                raise RuntimeError('PTB_UNSAFE_RECORD_OUTSIDE_RAW')
            variant_paths[v]=stem
        record_id=maybe_int(r['ecg_id'])
        label=dict(dataset='ptbxl',record_id=record_id,patient_key=normalize_patient_key(r['patient_id']),
                   age=scalar(age),sex=str(r['sex']).strip(),
                   af_code_present=int(bool(present_af)),afl_code_present=int(bool(present_afl)),
                   af_likelihood=flag_string(scalar(likelihood[c]) for c in present_af),
                   afl_likelihood=flag_string(scalar(likelihood[c]) for c in present_afl),
                   strat_fold=str(r['strat_fold']).strip(),all_rhythm_codes='|'.join(rhythm),
                   category=category(bool(present_af),bool(present_afl),readable),
                   age_status=adult_status(age),flags=flag_string(flags),af_codes='|'.join(present_af),
                   afl_codes='|'.join(present_afl),source_header=str(p.relative_to(raw)),
                   likelihood_dict=likelihood,initial_readable=readable)
        yield label,variant_paths
    print('PTB_DATABASE_ROWS='+str(len(t)))
    return dictionary


def read_comments(header):
    fields=defaultdict(list); raw_lines=[]
    for line in header.read_text(encoding='utf-8-sig',errors='replace').splitlines():
        if not line.lstrip().startswith('#'): continue
        raw_lines.append(line.strip())
        body=line.lstrip()[1:].strip()
        k, sep, v=body.partition(':')
        if sep:
            fields[k.strip().casefold()].append(v.strip())
        else:
            fields['_comment'].append(body)
    return fields,raw_lines


def explicit_patient_field(key):
    return bool(re.search(r'(?i)\b(patient|subject|participant|person)[ _-]?(id|identifier|key|number)\b',
                          key.replace('.',' ')))


def lsas_mapping(raw):
    """Read dataset's own condition/SNOMED mapping files; never assume AF/AFL IDs."""
    candidates=sorted([p for p in raw.rglob('*.csv')
                       if any(s in p.name.casefold() for s in ('snomed','condition','mapping','diagnos','labels'))])
    entries=[]; known=set(); af=set(); afl=set(); actual_files=[]
    for path in candidates:
        try:
            t=pd.read_csv(path,dtype=str,keep_default_na=False,encoding='utf-8-sig')
        except Exception:
            continue
        cols=list(t.columns)
        code_cols=[c for c in cols if any(s in c.casefold() for s in ('snomed','code','dx'))]
        name_cols=[c for c in cols if any(s in c.casefold() for s in ('description','full name','condition','diagnosis','name','acronym'))]
        if not code_cols or not name_cols:
            continue
        src=str(path.relative_to(raw))
        used=0
        for _,r in t.iterrows():
            code=str(r[code_cols[0]]).strip()
            if not re.fullmatch(r'\d{6,18}',code):
                continue
            names=' | '.join(str(r[c]).strip() for c in name_cols)
            known.add(code); used+=1
            desc=names.casefold()
            is_af=bool(re.search(r'atrial fibrillation',desc))
            is_afl=bool(re.search(r'atrial flutter',desc))
            if is_af: af.add(code)
            if is_afl: afl.add(code)
            entries.append(dict(dataset='lsas',code=code,description=names,
                                statement_category='condition_mapping',is_af=is_af,is_afl=is_afl,
                                source_file=src,exact_mapping_row=json.dumps(r.to_dict(),sort_keys=True,
                                                                             ensure_ascii=False)))
        if used:actual_files.append(src)
    if not af or not afl:
        raise RuntimeError('LSAS_AF_AFL_NOT_CONFIRMED_IN_DATASET_MAPPING '
                           f'mapping_files={actual_files} af={sorted(af)} afl={sorted(afl)}')
    if af & afl:
        raise RuntimeError('LSAS_AF_AND_AFL_CODES_AMBIGUOUS')
    print('LSAS_MAPPING_VERIFIED af='+','.join(sorted(af))+' afl='+','.join(sorted(afl))+
          ' sources='+','.join(actual_files))
    return entries, known, af, afl, candidates


def discover_person_evidence(raw, all_header_fields, csv_candidates):
    rows=[]
    for k,n in sorted(all_header_fields.items()):
        rows.append(dict(type='WFDB_HEADER_FIELD',source='*.hea',field=k,occurrences=n,
                         evidence='EXPLICIT_PATIENT_KEY_FIELD' if explicit_patient_field(k) else 'OBSERVED_FIELD'))
    for path in csv_candidates:
        try:
            columns=list(pd.read_csv(path,nrows=0).columns)
        except Exception:
            continue
        for c in columns:
            if explicit_patient_field(c) or re.search('(?i)^(record|ecg|file|id)(_| )?(id|name)?$',str(c)):
                rows.append(dict(type='CSV_COLUMN',source=str(path.relative_to(raw)),field=c,
                                 occurrences='',evidence='PERSON_KEY_CANDIDATE' if explicit_patient_field(c)
                                 else 'JOIN_FIELD_CANDIDATE'))
    for path in sorted(p for p in raw.rglob('*') if p.is_file()
                       and p.suffix.lower() in ('.txt','.md','.rst','.html')
                       and ('readme' in p.name.casefold() or 'description' in p.name.casefold())):
        if path.stat().st_size>2_000_000: continue
        for ln,line in enumerate(path.read_text(encoding='utf-8-sig',errors='replace').splitlines(),1):
            if re.search(r'(?i)\b(patient|subject|participant|person|individual|recording|unique)\b',line):
                rows.append(dict(type='DOCUMENT_STATEMENT',source=str(path.relative_to(raw))+':'+str(ln),
                                 field='',occurrences='',evidence=line.strip()[:400]))
    rows.append(dict(type='WEBSITE_STATEMENT',source='https://physionet.org/content/ecg-arrhythmia/1.0.0/',
                     field='',occurrences='',evidence='NOT_RETRIEVED_NO_NETWORK_PER_ORDER'))
    return rows


def lsas_table_link(raw, mapping_files):
    """Find strictly joinable record-to-patient or record-to-Dx tables, if any."""
    person={}; table_dx={}; inventory=[]
    candidates=sorted([p for p in raw.rglob('*.csv') if p not in mapping_files])
    for p in candidates:
        try: cols=list(pd.read_csv(p,nrows=0).columns)
        except Exception: continue
        id_cols=[c for c in cols if re.search('(?i)(record|ecg|file)',str(c)) and
                 re.search('(?i)(id|name|path|file)',str(c))]
        key_cols=[c for c in cols if explicit_patient_field(str(c))]
        dx_cols=[c for c in cols if re.search('(?i)(^dx$|diagnos|snomed)',str(c))]
        if not id_cols or not (key_cols or dx_cols): continue
        if p.stat().st_size>300_000_000:
            inventory.append(dict(file=str(p.relative_to(raw)),status='SKIPPED_OVERSIZE_CANDIDATE'))
            continue
        try: table=pd.read_csv(p,dtype=str,keep_default_na=False,encoding='utf-8-sig')
        except Exception as e:
            inventory.append(dict(file=str(p.relative_to(raw)),status='READ_ERROR:'+type(e).__name__))
            continue
        idc=id_cols[0]; kc=key_cols[0] if key_cols else None; dc=dx_cols[0] if dx_cols else None
        for _,row in table.iterrows():
            rid=str(row[idc]).strip().replace('\\','/').removesuffix('.hea')
            rid=rid.removesuffix('.mat').removesuffix('.dat')
            if not rid:continue
            # Only unique keys are accepted; collisions make this table non-joinable.
            if kc:
                person.setdefault(rid,set()).add(normalize_patient_key(row[kc]))
            if dc:
                table_dx.setdefault(rid,set()).add(tuple(parse_dx(row[dc])))
        inventory.append(dict(file=str(p.relative_to(raw)),status=f'JOIN_CANDIDATE id={idc} patient={kc} dx={dc}'))
    person={k:next(iter(v)) for k,v in person.items() if len(v)==1 and next(iter(v))}
    table_dx={k:next(iter(v)) for k,v in table_dx.items() if len(v)==1}
    return person,table_dx,inventory,candidates


def lsas_records(raw, known, af, afl, person_table, table_dx):
    headers=sorted(raw.rglob('*.hea'))
    if not headers:
        raise RuntimeError('LSAS_NO_WFDB_HEADERS_FOUND')
    all_header_fields=Counter()
    for h in headers:
        rid=str(h.relative_to(raw).with_suffix('')).replace('\\','/')
        fields,comments=read_comments(h)
        all_header_fields.update(fields)
        flags=[]
        dx=parse_dx(','.join(fields.get('dx',[])))
        if not dx: flags.append('EMPTY_DX')
        unknown=sorted(set(dx)-known)
        if unknown:flags.append('UNKNOWN_DX_CODES:'+','.join(unknown))
        if rid in table_dx and set(dx)!=set(table_dx[rid]):
            flags.append('HEADER_TABLE_DX_DISAGREEMENT')
        # For join, allow either complete relative path or unique basename matching (validated later).
        patient_candidates=[x for k,vs in fields.items() if explicit_patient_field(k) for x in vs]
        explicit_keys=set(normalize_patient_key(x) for x in patient_candidates)-{''}
        pkey=next(iter(explicit_keys)) if len(explicit_keys)==1 else ''
        if len(explicit_keys)>1:flags.append('CONFLICTING_PATIENT_KEYS_IN_HEADER')
        tkey=person_table.get(rid,'')
        if tkey and pkey and tkey!=pkey:flags.append('HEADER_TABLE_PATIENT_KEY_DISAGREEMENT')
        if not pkey:pkey=tkey
        age=number_or_none((fields.get('age') or [''])[0])
        if age is None:flags.append('MISSING_AGE')
        sex=(fields.get('sex') or [''])[0]
        readable=not any(f.startswith(('EMPTY_DX','UNKNOWN_DX','HEADER_TABLE_DX_DISAGREEMENT',
                                       'CONFLICTING_PATIENT','HEADER_TABLE_PATIENT')) for f in flags)
        if not pkey:flags.append('PATIENT_KEY_NOT_FOUND_FOR_RECORD')
        label=dict(dataset='lsas',record_id=rid,patient_key=pkey,age=scalar(age),sex=sex,
                   af_code_present=int(bool(set(dx)&af)),afl_code_present=int(bool(set(dx)&afl)),
                   af_likelihood='',afl_likelihood='',strat_fold='',
                   all_rhythm_codes='|'.join(sorted(dx)),
                   category=category(bool(set(dx)&af),bool(set(dx)&afl),readable),
                   age_status=adult_status(age),flags=flag_string(flags),
                   af_codes='|'.join(sorted(set(dx)&af)),afl_codes='|'.join(sorted(set(dx)&afl)),
                   source_header=str(h.relative_to(raw)),initial_readable=readable,dx_list=dx)
        yield label,{'raw':h.with_suffix('')},all_header_fields
    print('LSAS_HEADERS='+str(len(headers)))


def signal_digest(d):
    """SHA256 of canonical row-major signed 64-bit integer samples + shape.

    Data values are the unmodified WFDB digital samples. Canonical LE int64 makes
    representation independent of the wfdb/numpy internal integer dtype.
    No filtering, gain adjustment, or normalization is used in the hash.
    """
    if d.ndim!=2 or not np.issubdtype(d.dtype,np.integer):
        raise ValueError('DIGITAL_SIGNAL_NOT_INTEGER_2D')
    h=hashlib.sha256()
    h.update(b'A03-T01-RAW-DIGITAL-V1\x00')
    h.update(np.asarray(d.shape,dtype='<u8').tobytes())
    h.update(np.ascontiguousarray(d,dtype='<i8').tobytes())
    return h.hexdigest()


def clip_rails(fmt):
    fmt=str(fmt)
    m=re.match(r'^(80|212|16|24|32)(?:\+\d+)?$',fmt)
    if not m:
        return None
    actual=m.group(1)
    bits={'80':8,'212':12,'16':16,'24':24,'32':32}[actual]
    # WFDB fmt 80 is offset-binary stored; wfdb rdrecord returns decoded values.
    if actual=='80':return (-128,127)
    return (-(1<<(bits-1)),(1<<(bits-1))-1)


def scan_signal(dataset, record_id, variant, stem):
    out=dict(dataset=dataset,record_id=record_id,variant=variant,fs='',n_samples='',duration_s='',
             n_leads='',lead_names='',units='',nan_count='',zero_leads='',flat_leads='',
             adc_rail_count='',adc_rail_evaluable='',signal_sha256='',signal_dtype='',
             status='ERROR',error='')
    try:
        rec=wfdb.rdrecord(str(stem),physical=False)
        d=rec.d_signal
        if d is None:
            raise RuntimeError('WFDB_DIGITAL_SIGNAL_EMPTY')
        d=np.asarray(d)
        if d.ndim!=2 or not np.issubdtype(d.dtype,np.integer):
            raise RuntimeError('WFDB_DIGITAL_SIGNAL_NOT_INT_2D')
        n,l=d.shape
        fs=float(rec.fs)
        out.update(fs=scalar(fs),n_samples=n,duration_s=format(n/fs,'.8f'),n_leads=l,
                   lead_names='|'.join(str(x) for x in rec.sig_name),
                   units='|'.join(str(x) for x in rec.units),
                   signal_sha256=signal_digest(d),signal_dtype=str(d.dtype))
        if l!=12:out['error']='LEAD_COUNT_NOT_12'
        out['zero_leads']='|'.join(str(rec.sig_name[j]) for j in range(l) if np.all(d[:,j]==0))
        out['flat_leads']='|'.join(str(rec.sig_name[j]) for j in range(l) if np.all(d[:,j]==d[0,j])) if n else ''
        rail_count=0; eval_count=0
        for j in range(l):
            fmt=rec.fmt[j] if j<len(rec.fmt) else ''
            rails=clip_rails(fmt)
            if rails:
                rail_count+=int(np.count_nonzero((d[:,j]==rails[0]) | (d[:,j]==rails[1])))
                eval_count+=n
        out['adc_rail_count']=rail_count
        out['adc_rail_evaluable']=eval_count
        # Reading physical=True is used solely to measure missing/NaN values;
        # it does not alter the raw digital data or its SHA256.
        phys=wfdb.rdrecord(str(stem),physical=True)
        if phys.p_signal is None:
            raise RuntimeError('WFDB_PHYSICAL_SIGNAL_EMPTY')
        p=np.asarray(phys.p_signal)
        if p.shape!=d.shape:
            raise RuntimeError('WFDB_DIGITAL_PHYSICAL_SHAPE_MISMATCH')
        out['nan_count']=int(np.count_nonzero(np.isnan(p)))
        out['status']='OK'
    except Exception as e:
        out['status']='ERROR'
        out['error']=(out['error']+'|' if out['error'] else '')+type(e).__name__+':'+str(e)[:250]
    return out


def checkpoint_connection(path,script_hash,manifest_fingerprint):
    if path != ':memory:':
        path.parent.mkdir(parents=True,exist_ok=True)
    conn=sqlite3.connect(path)
    conn.execute('CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
    conn.execute('CREATE TABLE IF NOT EXISTS rows (dataset TEXT NOT NULL, id TEXT NOT NULL, '
                 'payload TEXT NOT NULL, PRIMARY KEY(dataset,id))')
    expected={'script_hash':script_hash,'manifest_fingerprint':manifest_fingerprint,
              'project_id':PROJECT,'task_id':TASK}
    found=dict(conn.execute('SELECT key,value FROM meta').fetchall())
    if found and found!=expected:
        conn.close()
        raise RuntimeError('STALE_CHECKPOINT=BLOCKED do not reuse a checkpoint from different '
                           'code/dataset: '+str(path))
    if not found:
        conn.executemany('INSERT INTO meta VALUES (?,?)',sorted(expected.items()))
        conn.commit()
    return conn


def save_one(conn, dataset, record_id, label, signals):
    payload=json.dumps(dict(label=label,signals=signals),sort_keys=True,ensure_ascii=False)
    conn.execute('INSERT INTO rows(dataset,id,payload) VALUES (?,?,?)',(dataset,record_id,payload))


def audited_labels(raw, dataset, descriptions, conn):
    records=[]; signals=[]; reused=0; done=0
    for label,paths in descriptions:
        rid=label['record_id']
        cached=conn.execute('SELECT payload FROM rows WHERE dataset=? AND id=?',(dataset,rid)).fetchone()
        if cached:
            value=json.loads(cached[0]); lab=value['label']; sig=value['signals']; reused+=1
        else:
            sig=[scan_signal(dataset,rid,v,stem) for v,stem in sorted(paths.items())]
            lab={k:v for k,v in label.items() if k not in ('initial_readable','likelihood_dict','dx_list')}
            # HR is the primary PTB signal; LR is also checked and retained in variant columns.
            primary=next((s for s in sig if s['variant']=='hr'),sig[0])
            for k in ('fs','n_samples','n_leads','lead_names','units'):
                lab[k]=primary[k]
            for s in sig:
                if dataset=='ptbxl':
                    lab['fs_'+s['variant']]=s['fs']
                    lab['n_samples_'+s['variant']]=s['n_samples']
            lab['raw_signal_sha256']=primary['signal_sha256']
            flags=set(x for x in lab['flags'].split('|') if x)
            for s in sig:
                if s['status']!='OK':
                    flags.add('UNREADABLE_SIGNAL_'+s['variant'])
                elif s['n_leads']!=12:
                    flags.add('NON_12_LEAD_SIGNAL_'+s['variant'])
            if any('UNREADABLE_SIGNAL' in f or 'NON_12_LEAD' in f for f in flags):
                lab['category']='unreadable'
            lab['flags']='|'.join(sorted(flags))
            save_one(conn,dataset,rid,lab,sig)
            done+=1
        records.append(lab)
        signals.extend(sig)
        if (reused+done)%100==0:
            conn.commit()
        if (reused+done)%1000==0:
            print(f'RECORD_PROGRESS dataset={dataset} completed={done+reused} '
                  f'new={done} reused={reused} peak_ram_mb={peak_rss_mb()}',flush=True)
    conn.commit()
    print(f'RECORD_AUDIT_DONE dataset={dataset} N={len(records)} new={done} reused={reused}',flush=True)
    return records,signals


def patient_rows(records,dataset):
    by=defaultdict(list)
    for r in records:
        if r['patient_key']:
            by[r['patient_key']].append(r)
    people=[]; overlaps=[]
    for key,rr in sorted(by.items()):
        folds=sorted(set(str(r['strat_fold']) for r in rr if r['strat_fold']))
        if len(folds)>1:overlaps.append(dict(patient_key=key,folds='|'.join(folds),n_records=len(rr)))
        states=[r['age_status'] for r in rr]
        if 'missing_age' in states:astate='missing_age'
        elif 'age_ge_18' in states and 'age_below_18' in states:astate='age_conflict'
        elif 'age_ge_18' in states:astate='age_ge_18'
        else:astate='age_below_18'
        if any(r['category']=='unreadable' for r in rr):
            # Conservative rule: do not use incomplete records to assign a person label.
            cat='unreadable'
        else:
            cat=category(any(int(r['af_code_present']) for r in rr),
                         any(int(r['afl_code_present']) for r in rr))
        people.append(dict(dataset=dataset,patient_key=key,record_count=len(rr),
                           age_status=astate,strat_fold=folds[0] if len(folds)==1 else 'MULTI_FOLD',
                           category=cat,any_unreadable=int(any(r['category']=='unreadable' for r in rr)),
                           unique_record_ages='|'.join(sorted(set(r['age'] for r in rr if r['age'])))))
    hist=Counter(len(x) for x in by.values())
    return people,overlaps,[dict(records_per_patient=n,patients=c) for n,c in sorted(hist.items())]


def counts_table(dataset,records,persons):
    rows=[]
    for unit,rr in [('record',records),('person',persons)]:
        if not rr:continue
        groups={'ALL':rr}
        if dataset=='ptbxl':
            folds=sorted(set(str(r['strat_fold']) for r in rr))
            for f in folds: groups[f]=[r for r in rr if str(r['strat_fold'])==f]
        for fold,items in groups.items():
            subsets={
              'all':items,
              'age_ge_18':[x for x in items if x['age_status']=='age_ge_18'],
              'missing_age':[x for x in items if x['age_status']=='missing_age'],
              'age_below_18':[x for x in items if x['age_status']=='age_below_18'],
              'age_conflict':[x for x in items if x['age_status']=='age_conflict']}
            for name,units in subsets.items():
                c=Counter(x['category'] for x in units)
                if sum(c.values())!=len(units) or any(x not in CATS for x in c):
                    raise RuntimeError('CATEGORY_COUNT_GATE_FAIL')
                rows.append(dict(dataset=dataset,analysis_unit=unit,subset=name,strat_fold=fold,
                                 N=len(units),**{k:c.get(k,0) for k in CATS}))
    return rows


def ptb_likelihood_count(labels,orig):
    byid={r['record_id']:r for r in labels}
    modes=sorted(set('exact_'+scalar(v) for l in orig.values() for v in l.values()))
    modes=['any_present','exact_100']+[m for m in modes if m!='exact_100']
    out=[]
    for mode in modes:
        for r in labels:
            likelihood=orig.get(r['record_id'],{})
            scp_af=set(r['af_codes'].split('|'))-{''}
            scp_afl=set(r['afl_codes'].split('|'))-{''}
            if mode=='any_present':
                a=bool(scp_af);b=bool(scp_afl)
            else:
                exact=100. if mode=='exact_100' else float(mode.removeprefix('exact_'))
                a=any(likelihood[c]==exact for c in scp_af)
                b=any(likelihood[c]==exact for c in scp_afl)
            # Never overwrite unreadable categories using the likelihood mode.
            cat=category(a,b,r['category']!='unreadable')
            out.append(dict(record_id=r['record_id'],patient_key=r['patient_key'],
                            age=r['age'],age_status=r['age_status'],strat_fold=r['strat_fold'],
                            af_code_present=int(a),afl_code_present=int(b),
                            category=cat,mode=mode))
    result=[]
    for mode in modes:
        selected=[r for r in out if r['mode']==mode]
        person,_,_=patient_rows(selected,'ptbxl')
        for row in counts_table('ptbxl',selected,person):
            result.append(dict(likelihood_mode=mode,**row))
    return result


def brier_table(records,people):
    rows=[]
    for unit,items in [('record',records),('person',people)]:
        if not items:continue
        N=len(items); n=sum(x['category']=='AFL_only' for x in items)
        for p in ('0.05','0.10','0.20','0.30','0.50'):
            v=(n/N)*(1-2*float(p)) if N else 0
            rows.append(dict(dataset='lsas',unit=unit,N=N,n_AFL_only=n,p=p,
                             delta_brier=f'{v:.12f}',formula='(n_AFL_only / N) * (1 - 2*p)'))
    return rows


def summarize_signals(signals):
    rows=[]
    for (d,v),ss in sorted(group_signals(signals).items()):
        ok=[s for s in ss if s['status']=='OK']
        rows.append(dict(dataset=d,variant=v,records=len(ss),readable=len(ok),unreadable=len(ss)-len(ok),
                         fs_distribution=json.dumps(dict(sorted(Counter(str(s['fs']) for s in ok).items())),sort_keys=True),
                         n_leads_distribution=json.dumps(dict(sorted(Counter(str(s['n_leads']) for s in ok).items())),sort_keys=True),
                         lead_order_distribution=json.dumps(dict(sorted(Counter(s['lead_names'] for s in ok).items())),sort_keys=True),
                         unit_distribution=json.dumps(dict(sorted(Counter(s['units'] for s in ok).items())),sort_keys=True),
                         duration_s_distribution=json.dumps(dict(sorted(Counter(s['duration_s'] for s in ok).items())),sort_keys=True),
                         total_nan=sum(int(s['nan_count']) for s in ok),
                         records_with_flat_leads=sum(bool(s['flat_leads']) for s in ok),
                         records_with_zero_leads=sum(bool(s['zero_leads']) for s in ok),
                         total_adc_rail_samples=sum(int(s['adc_rail_count']) for s in ok),
                         samples_with_known_adc_rails=sum(int(s['adc_rail_evaluable']) for s in ok)))
    return rows


def group_signals(rows):
    d=defaultdict(list)
    for r in rows:d[(r['dataset'],r['variant'])].append(r)
    return d


def duplicate_groups(signals):
    by=defaultdict(list)
    for s in signals:
        if s['signal_sha256']:
            by[s['signal_sha256']].append(s)
    groups=[]
    for digest,items in sorted(by.items()):
        if len(items)<2:continue
        datasets=set(s['dataset'] for s in items)
        grp='CROSS_DATASET' if len(datasets)>1 else 'WITHIN_DATASET'
        for s in items:
            groups.append(dict(group_sha256=digest,group_type=grp,group_size=len(items),
                               dataset=s['dataset'],record_id=s['record_id'],variant=s['variant']))
    return groups


def md_cell(s):return str(s).replace('|','/').replace('\n',' ')


def label_dictionary_markdown(rows):
    lines=['# A03-T01 | Dataset label dictionary','',
           'All entries derive from the official dataset mapping files found locally.','',
           '| Dataset | Code | Description | Category | AF | AFL | Source file |',
           '|---|---|---|---|---|---|---|']
    for r in sorted(rows,key=lambda x:(x['dataset'],x['code'],x['source_file'])):
        lines.append('| '+' | '.join(md_cell(r[k]) for k in ['dataset','code','description',
                     'statement_category','is_af','is_afl','source_file'])+' |')
    return ('\n'.join(lines)+'\n').encode('utf-8')


def md_counts(title,rows):
    lines=['## '+title,'','| Unit | Age subset | Fold | N | AF only | AFL only | Both | Neither | Unreadable |',
           '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['strat_fold']=='ALL':
            lines.append('| '+' | '.join(str(r[k]) for k in ['analysis_unit','subset','strat_fold',
                                     'N','AF_only','AFL_only','AF_and_AFL','neither','unreadable'])+' |')
    lines.append('')
    return '\n'.join(lines)


def audit(project_root, fresh=False):
    project_root=Path(project_root).resolve()
    check_project(project_root)
    c=config(project_root)
    out=c['outputs'];out.mkdir(parents=True,exist_ok=True)
    timer=Timer()
    # A global hard stop: never enter B-H without both fully verified in this task.
    integrity_file=out/'integrity_verification.csv'
    if not integrity_file.is_file():
        raise RuntimeError('INTEGRITY_GATE_NOT_PASSED')
    integ=pd.read_csv(integrity_file,dtype=str,keep_default_na=False)
    if set(integ['dataset'])!={'ptb','lsas'} or any(int(row['mismatch_count']) or int(row['missing_count'])
                                                     or int(row['ambiguous_count']) for _,row in integ.iterrows()):
        raise RuntimeError('INTEGRITY_GATE_BAD_RECEIPT')
    for d in ('ptb','lsas'):
        if not c[d+'_raw'].is_dir() or sha256_file(c[d+'_zip_hash']) is None:
            raise RuntimeError('INTEGRITY_INPUT_MISSING')
    script_hash=hashlib.sha256((sha256_file(Path(__file__))+
                  sha256_file(Path(__file__).with_name('t01_common.py'))).encode('ascii')).hexdigest()
    finger=hashlib.sha256(integrity_file.read_bytes()).hexdigest()
    conn=checkpoint_connection(':memory:' if fresh else out/'.checkpoint'/'T01_records.sqlite3',
                               script_hash,finger)
    print('A03_T01_LABEL_AUDIT script_sha256='+script_hash+' integrity_receipt_sha256='+finger,flush=True)
    try:
        ptb_raw=c['ptb_raw']; lsas_raw=c['lsas_raw']
        db=find_filename([ptb_raw],'ptbxl_database.csv')
        scp_path=find_filename([ptb_raw],'scp_statements.csv')
        scp_map,ptb_af,ptb_afl,ptb_dictionary=scp_statements(scp_path)
        ptb_original={}
        def ptb_generator():
            for label,paths in ptb_records(ptb_raw):
                ptb_original[label['record_id']]=label['likelihood_dict']
                yield label,paths
        ptb_labels,ptb_signals=audited_labels(ptb_raw,'ptbxl',ptb_generator(),conn)
        lsas_dict,known,lsas_af,lsas_afl,mapping_files=lsas_mapping(lsas_raw)
        person_table,table_dx,joined_inventory,non_mapping_csv=lsas_table_link(lsas_raw,mapping_files)
        all_header_fields=Counter()
        def lsas_generator():
            for label,paths,observed_fields in lsas_records(lsas_raw,known,lsas_af,lsas_afl,
                                                             person_table,table_dx):
                # Count per record, not cumulatively.
                if observed_fields:
                    pass
                yield label,paths
        lsas_labels,lsas_signals=audited_labels(lsas_raw,'lsas',lsas_generator(),conn)
        # Re-scan header metadata only (no signal reads) to produce a deterministic field inventory.
        for h in sorted(lsas_raw.rglob('*.hea')):
            fields,_=read_comments(h)
            all_header_fields.update(fields)
        patient_evidence=discover_person_evidence(lsas_raw,all_header_fields,sorted(set(mapping_files+non_mapping_csv)))
        patient_evidence.extend(dict(type='JOIN_ANALYSIS',source=r['file'],field='',occurrences='',
                                     evidence=r['status']) for r in joined_inventory)
        ptb_person,ptb_cross,ptb_hist=patient_rows(ptb_labels,'ptbxl')
        lsas_person,lsas_cross,lsas_hist=patient_rows(lsas_labels,'lsas')
        if not lsas_person:
            patient_evidence.append(dict(type='PATIENT_KEY_STATUS',source='LSAS',field='',
                                         occurrences=len(lsas_labels),evidence='PATIENT_KEY_NOT_FOUND'))
        print('PATIENT_KEY_STATUS='+('FOUND '+str(len(lsas_person)) if lsas_person else 'PATIENT_KEY_NOT_FOUND'),
              flush=True)
        # Do not label unidentified records as persons or infer uniqueness from ECG filenames.
        datasets=[('ptbxl',ptb_labels,ptb_signals,ptb_person),
                  ('lsas',lsas_labels,lsas_signals,lsas_person)]
        for d,labels,signals,people in datasets:
            if len({r['record_id'] for r in labels})!=len(labels):
                raise RuntimeError('RECORD_ID_DUPLICATE='+d)
            if any(r['category'] not in CATS for r in labels):
                raise RuntimeError('CATEGORY_INVALID='+d)
            expected=sum(1 for _ in (ptb_raw.rglob('*.hea') if d=='ptbxl' else lsas_raw.rglob('*.hea')))
            if d=='lsas' and len(labels)!=expected:
                raise RuntimeError(f'LSAS_HEADER_COUNT_MISMATCH labels={len(labels)} headers={expected}')
            write_csv(out,d+'_labels.csv',LABEL_COLS,
                      [dict(r,patient_key=r['patient_key'] or 'NA') for r in labels])
            write_csv(out,'signals_'+d+'.csv',SIGNAL_COLS,signals)
            write_csv(out,'counts_'+d+'.csv',COUNT_COLS,counts_table(d,labels,people))
            if people:
                write_csv(out,'persons_'+d+'.csv',
                          ['dataset','patient_key','record_count','age_status','strat_fold','category',
                           'any_unreadable','unique_record_ages'],people)
        dictrows=sorted(ptb_dictionary+lsas_dict,key=lambda r:(r['dataset'],r['code'],r['source_file']))
        write_csv(out,'label_dictionary.csv',
                  ['dataset','code','description','statement_category','is_af','is_afl','source_file',
                   'exact_mapping_row'],dictrows)
        atomic_new(out/'label_dictionary.md',label_dictionary_markdown(dictrows))
        write_csv(out,'lsas_patient_key_evidence.csv',
                  ['type','source','field','occurrences','evidence'],patient_evidence)
        write_csv(out,'ptbxl_records_per_patient.csv',['records_per_patient','patients'],ptb_hist)
        write_csv(out,'ptbxl_crossfold_patients.csv',['patient_key','folds','n_records'],ptb_cross)
        if lsas_person:
            write_csv(out,'lsas_records_per_patient.csv',['records_per_patient','patients'],lsas_hist)
        all_signals=ptb_signals+lsas_signals
        offenders=[dict(dataset=s['dataset'],record_id=s['record_id'],variant=s['variant'],
                        status=s['status'],error=s['error'],nan_count=s['nan_count'],
                        zero_leads=s['zero_leads'],flat_leads=s['flat_leads'],
                        adc_rail_count=s['adc_rail_count']) for s in all_signals
                   if s['status']!='OK' or s['error'] or (s['nan_count'] and int(s['nan_count'])>0)
                   or s['zero_leads'] or s['flat_leads'] or
                   (s['adc_rail_count'] and int(s['adc_rail_count'])>0)]
        write_csv(out,'signal_offenders.csv',
                  ['dataset','record_id','variant','status','error','nan_count','zero_leads',
                   'flat_leads','adc_rail_count'],offenders)
        summary=summarize_signals(all_signals)
        write_csv(out,'signal_summary.csv',
                  ['dataset','variant','records','readable','unreadable','fs_distribution',
                   'n_leads_distribution','lead_order_distribution','unit_distribution',
                   'duration_s_distribution','total_nan','records_with_flat_leads',
                   'records_with_zero_leads','total_adc_rail_samples',
                   'samples_with_known_adc_rails'],summary)
        write_csv(out,'raw_signal_sha256.csv',HASH_COLS,
                  [dict(dataset=s['dataset'],record_id=s['record_id'],variant=s['variant'],
                        sha256=s['signal_sha256'],n_samples=s['n_samples'],n_leads=s['n_leads'])
                   for s in all_signals])
        write_csv(out,'duplicate_groups.csv',
                  ['group_sha256','group_type','group_size','dataset','record_id','variant'],
                  duplicate_groups(all_signals))
        discrepancies=[]
        for d,labels,_,_ in datasets:
            for r in labels:
                for f in r['flags'].split('|'):
                    if any(t in f for t in ('UNKNOWN','EMPTY_DX','DISAGREEMENT','SCP_PARSE')):
                        discrepancies.append(dict(dataset=d,record_id=r['record_id'],flag=f))
        write_csv(out,'label_discrepancies.csv',['dataset','record_id','flag'],discrepancies)
        likelihood_counts=ptb_likelihood_count(ptb_labels,ptb_original)
        write_csv(out,'counts_ptbxl_likelihood.csv',['likelihood_mode']+COUNT_COLS,likelihood_counts)
        write_csv(out,'delta_brier_lsas.csv',
                  ['dataset','unit','N','n_AFL_only','p','delta_brier','formula'],
                  brier_table(lsas_labels,lsas_person))
        # CSV output determinism is confirmed on every rerun by atomic_new, which
        # refuses a changed existing CSV; the manifest covers every CSV.
        csv_files=sorted(out.glob('*.csv'))
        manifest=''.join(f'{sha256_file(p)}  {p.name}\n' for p in csv_files).encode('ascii')
        atomic_new(out/'MANIFEST.sha256',manifest)
        report_lines=[
            '# EXECUTOR REPORT | NCHU_5090_A03-T01','',
            '## Scope and execution','',
            '- Scope: G0 data integrity and neutral label/cohort count audit (A-H).',
            '- All raw source files and locked research plans are read-only by design.',
            '- No calibration/test splits, models, inference thresholds or filtering were performed.',
            '- Commands: `python -m unittest discover -s tests -p test_t01*.py -v`; '
             '`python -u src/t01_integrity.py --project-root .`; '
             '`python -u src/t01_label_audit.py --project-root .`; '
             '`python -u src/t01_label_audit.py --project-root . --fresh`.',
            '- Unit tests (reported by wrapper): '+os.environ.get('A03_T01_UNIT_TESTS','NOT_VERIFIED')+
             '; see terminal log for test names and assertions.',
            '- Environment: Python '+sys.version.split()[0]+', numpy '+np.__version__+
             ', pandas '+pd.__version__+', wfdb '+str(getattr(wfdb,'__version__','not_reported'))+', OS '+platform.platform()+'.',
            '- Runtime and peak process RAM: see terminal log; these are invocation-dependent.',
            '- Frozen source files: not modified by T01; no before/after hash comparison performed.',
            '- Python environment: see terminal log. Code script fingerprint: `'+script_hash+'`.',
            '- Dataset SHA-256 and official checksum audit: `outputs/T01/integrity_verification.csv`.',
            '- Config: `configs/t01_paths.yaml`, SHA256 `'+sha256_file(project_root/'configs/t01_paths.yaml')+'`.',
            '- Output manifest: `outputs/T01/MANIFEST.sha256`.','',
            '## Dataset label-code confirmation','',
            '- PTB AF: '+', '.join(sorted(ptb_af))+'; PTB AFL: '+', '.join(sorted(ptb_afl))+'.',
            '- LSAS AF: '+', '.join(sorted(lsas_af))+'; LSAS AFL: '+', '.join(sorted(lsas_afl))+'.',
            '- Exact mapping rows: `outputs/T01/label_dictionary.csv`; combined table: `label_dictionary.md`.','',
            md_counts('PTB-XL cohort counts (all folds)',counts_table('ptbxl',ptb_labels,ptb_person)),
            md_counts('LSAS cohort counts',counts_table('lsas',lsas_labels,lsas_person)),
            '## Patient identity and records','',
            '- PTB-XL: '+str(len(ptb_person))+' unique keyed persons; '
             +str(len(ptb_cross))+' persons span more than one strat_fold.',
            '- PTB-XL records-per-person histogram: `outputs/T01/ptbxl_records_per_patient.csv`.',
            '- LSAS: '+(str(len(lsas_person))+' explicit keyed persons.' if lsas_person
                         else '`PATIENT_KEY_NOT_FOUND`. No person-level counts calculated.'),
            '- LSAS records without an explicit keyed person: '+str(sum(not r['patient_key'] for r in lsas_labels))+'.',
            '- LSAS header field inventory, mapping candidates, and document statements: '
             '`outputs/T01/lsas_patient_key_evidence.csv`.',
            '- Person-category rule: if any source record is unreadable, the person is unreadable; '
             'otherwise AF/AFL presence is the union of observed records.',
            '- Person-age rule: any missing age -> `missing_age`; conflicting adult/minor '
             'ages -> `age_conflict`; no age is imputed.','',
            '## Label discrepancy and signal sanity','',
            '- Label discrepancy flags: '+str(len(discrepancies))+'; file: `label_discrepancies.csv`.',
            '- Signal offender rows: '+str(len(offenders))+'; file: `signal_offenders.csv`.',
            '- Signal summaries and raw digital hashes: `signal_summary.csv`, '
             '`raw_signal_sha256.csv`, `duplicate_groups.csv`.',
            '- For PTB-XL, `filename_hr` supplies primary fs/n_samples and `filename_lr` '
             'has separate columns; both source signal variants are audited.',
            '- Raw signal hash: SHA-256 of an unfiltered digital integer array, '
             'canonicalized as little-endian int64 with (n_samples, n_leads) shape prefix; '
             'equal hashes identify exact equality of digital sample values and shape.',
            '- ADC clipping proxy counts samples at format-defined digital rails '
             '(not the observed per-record extrema); physical WFDB read is used only for NaN counts.',
            '- `unreadable` includes unparseable/unknown labels, missing Dx, WFDB read errors '
             'or non-12-lead arrays; no records are filtered.',
            '- PTB likelihood: all likelihood values are preserved; `counts_ptbxl_likelihood.csv` '
             'reports any presence, exactly 100, and every exactly observed value.',
            '- LSAS ΔBrier: `delta_brier_lsas.csv`, deterministic formula '
             '`(n_AFL_only/N) * (1 - 2*p)` at p = 0.05, 0.10, 0.20, 0.30, 0.50.','',
            '## Technical gate','',
            '- Integrity: passed for both sources before B-H.',
            '- Row count and category assignment: validated in this script.',
            '- Existing CSVs are reused only if their SHA-256 matches reconstructed bytes.',
            '- Per-record SQL checkpoint is accepted only when script and integrity receipt hashes match.',
            '- Full PC execution and tests: confirm from the terminal log; this report does not assert '
             'successful unit tests without corresponding logs.',
            '- Director approval: NOT_PERFORMED.',''
        ]
        atomic_new(c['report'],('\n'.join(report_lines)).encode('utf-8'))
        print('A03_T01_OUTPUT_CSV_COUNT='+str(len(csv_files)),flush=True)
        print('A03_T01_OUTPUT_MANIFEST_SHA256='+sha256_file(out/'MANIFEST.sha256'),flush=True)
        print('A03_T01_LABEL_GATE=PASS '+timer.summary(),flush=True)
    finally:
        conn.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',required=True)
    p.add_argument('--fresh',action='store_true',help='Ignore existing per-record checkpoint; verify identical outputs')
    args=p.parse_args()
    try:
        print_environment()
        audit(args.project_root, fresh=args.fresh)
    except Exception as exc:
        print('A03_T01_LABEL_GATE=FAIL '+type(exc).__name__+': '+str(exc),file=sys.stderr,flush=True)
        raise SystemExit(3)
