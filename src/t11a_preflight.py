"""Read-only preflight of frozen metadata, hash inventories and model stack."""
import csv, json, re, shutil, sys, hashlib, unicodedata
from pathlib import Path
from t11a_core import check,sha,read,bit,FIELDS,parse_sums,inventory,curl,head
from t11a_pipeline import get_pipeline,validate_fallback,load_models
T09='519a53d8e391d0b5a45ebaec72a72cd7779974938441201b90007a42c0985cc9'
T08='e487cbd3616b2b5c5892bfb6481790cd817986780355cb4470dd3d429f763a97'
T07B='8bbba3c5b8be9c5dab78ab247110a971839529e4164549f9503bdf3e9e1c154d'

def columns(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return next(csv.reader(f))
def need(p):check(p.is_file() and not p.is_symlink(),'MISSING_FILE '+str(p));return p

def manifest_csvs(folder):
    p=need(folder/'MANIFEST.sha256');files=[]
    for line in p.read_text(encoding='utf-8-sig').splitlines():
        m=re.fullmatch(r'([0-9a-fA-F]{64})\s+\*?(.+)',line.strip());check(m is not None,'MANIFEST_FORMAT '+str(p))
        q=(folder/m[2]).resolve();check(q.is_relative_to(folder.resolve()),'MANIFEST_ESCAPE');
        if q.suffix.lower()=='.csv':
            check(sha(need(q))==m[1].lower(),'HASH_INVENTORY_MANIFEST_DRIFT '+str(q));files.append(q)
    return sorted(files)

# These are explicit hash-domain column names, not generic file SHA-256 columns.
DIGITAL=('signal_sha256','canonical_digital_sha256','sha256_digital_array','digital_sha256','sha256_signal','digital_hash','sha256_canonical_digital','signal_hash_sha256','sha256_int16','sha256_digital','digital_array_sha256','signal_sha256_int16','sha256_signal_int16','sha256_digital_int16','sha256_digital_array_v1','digital_hash_sha256','canonical_digital_hash','sha256_signal_digital')
RAW_ARRAY=('sha256_raw_array_v1','raw_array_sha256')

def prior_hashes(root):
    digital=set();raw_array=set();sources=[]
    for task in ('T01','T07','T07b'):
        found=0
        for p in manifest_csvs(root/'outputs'/task):
            if 'mimic' in p.name.lower():continue
            h=columns(p)
            # Do not treat duplicate-group-only files as a full inventory; include
            # any explicit signal hash columns in frozen record-level tables.
            idcols=[c for c in ('record_id','subject_id','ecg_id','ECG_ID','study_id','patient_id','record','record_name') if c in h]
            if not idcols:continue
            for col in (*DIGITAL,*RAW_ARRAY):
                if col not in h:continue
                vals=set();count=0
                for r in read(p,(col,)):
                    x=r[col].strip().lower()
                    if x in ('','na','n/a','none','null'):continue
                    check(re.fullmatch(r'[0-9a-f]{64}',x) is not None,'HASH_FORMAT '+str(p)+' '+col);vals.add(x);count+=1
                if not vals:continue
                domain='DIGITAL' if col in DIGITAL else 'RAW_ARRAY_V1'
                (digital if domain=='DIGITAL' else raw_array).update(vals)
                sources.append(dict(task=task,file=p.relative_to(root).as_posix(),column=col,domain=domain,rows_with_hash=count,unique_hashes=len(vals),file_sha256=sha(p)))
                if not any(x in p.name.lower() for x in ('duplicate','group','summary')):found+=1
                print('T11A_HASH_INVENTORY '+json.dumps(sources[-1],sort_keys=True),flush=True)
        check(found>0,'HASH_INVENTORY_SCHEMA_UNRESOLVED '+task+' available='+str([(p.name,columns(p)) for p in manifest_csvs(root/'outputs'/task)]))
    check(bool(digital),'NO_PRIOR_DIGITAL_HASHES')
    return digital,raw_array,sources

def ambiguous_ids(root):
    # T07 full-label audit, not a new regex. Require exact evidence of six records.
    candidates=[]
    for p in manifest_csvs(root/'outputs/T07'):
        if 'mimic' not in p.name.lower():continue
        h=columns(p); ids=next((c for c in ('study_id','selected_study_id','record_id') if c in h),None)
        if ids is None:continue
        for flag in h:
            explicit='ambig' in flag.lower();reason_col=flag.lower() in ('label_status','label_reason','unreadable_reason','machine_label_status','machine_label_reason','label_error','status','reason')
            if not explicit and not reason_col:continue
            rows=read(p,(ids,flag));out=set();valid=True
            for r in rows:
                v=r[flag].strip().lower()
                if v in ('','0','false','no','none','na','n/a','[]','{}'):continue
                positive=(v in ('1','true','yes','ambiguous','ambiguous_token','ambiguous_label') or (v.isdigit() and int(v)>0)) if explicit else bool(re.search(r'\bambiguous(?:[_ -](?:token|label))?\b',v))
                if explicit and ('token' in flag.lower() or 'text' in flag.lower()) and not positive:positive=True
                if not explicit and not positive:continue
                if positive:
                    rid=r[ids].strip().split(':')[-1]
                    if not rid.isdigit():valid=False;break
                    out.add(rid)
                else:valid=False;break
            if valid and len(out)==6:candidates.append((p,flag,out))
        # Dedicated exact ambiguous-record table may encode one row per record.
        if 'ambig' in p.name.lower():
            rows=read(p,(ids,));out={r[ids].strip().split(':')[-1] for r in rows}
            if len(out)==6 and all(x.isdigit() for x in out):candidates.append((p,'DEDICATED_TABLE',out))
    check(bool(candidates),'AMBIGUOUS_6_EVIDENCE_UNRESOLVED '+str([(p.name,columns(p)) for p in manifest_csvs(root/'outputs/T07') if 'mimic' in p.name.lower()]))
    p,col,ids=candidates[0];check(all(v==ids for _,_,v in candidates),'AMBIGUOUS_EVIDENCE_CONFLICT');print(f'T11A_AMBIGUOUS_EVIDENCE={p.name}:{col} N=6',flush=True);return ids

def metadata_join(p,selected,require_path=False):
    h=columns(p);check({'subject_id','study_id'}<=set(h),'METADATA_ID_SCHEMA '+str(p)+' '+str(h))
    # Official release record_list path field, if present, must agree.
    pc=next((c for c in ('path','waveform_path','file_name','filename','record_path') if c in h),None)
    if require_path:check(pc is not None,'RECORD_LIST_PATH_SCHEMA '+str(h))
    seen=set()
    with p.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            sid=r['subject_id'];study=r['study_id']
            if sid not in selected or study!=selected[sid]['selected_study_id']:continue
            check(sid not in seen,'METADATA_DUPLICATE_SELECTED '+p.name);seen.add(sid)
            if require_path:
                v=r[pc].replace('\\','/').removeprefix('./').removesuffix('.hea').removesuffix('.dat');v=v if v.startswith('files/') else 'files/'+v
                check(v==selected[sid]['waveform_path'],'METADATA_PATH_MISMATCH '+sid)
    missing=set(selected)-seen
    check(not missing or (not require_path and all(bit(selected[k]['machine_label_unreadable']) for k in missing)),'METADATA_SELECTED_JOIN_MISMATCH '+p.name+f' got={len(seen)} expected={len(selected)}');print(f'T11A_METADATA_JOIN={p.name} N={len(seen)} MISSING_FLAGGED_UNREADABLE={len(missing)} columns={h}',flush=True)

def registry_header(text):
    text=unicodedata.normalize('NFKD',text.casefold().replace('đ','d'))
    text=''.join(c for c in text if not unicodedata.combining(c))
    return re.sub(r'[^a-z0-9]+',' ',text).strip()

def registry_edit(path,total=None,before=None):
    # Identify the insertion position in the original bytes, retaining BOM,
    # newline convention and every byte outside the inserted row.
    before=path.read_bytes() if before is None else before
    bom=3 if before.startswith(b'\xef\xbb\xbf') else 0
    rawlines=before[bom:].splitlines(keepends=True)
    lines=[x.decode('utf-8').rstrip('\r\n') for x in rawlines];candidates=[]
    for i,line in enumerate(lines[:-1]):
        if not line.strip().startswith('|') or not lines[i+1].strip().startswith('|'):continue
        hs=[x.strip() for x in line.strip().strip('|').split('|')]
        sep=[x.strip() for x in lines[i+1].strip().strip('|').split('|')]
        if len(hs)!=len(sep) or not all(re.fullmatch(r':?-{2,}:?',x) for x in sep):continue
        norm=[registry_header(x) for x in hs]
        if not any('dataset' in x or 'source' in x or 'data set' in x or x in ('bo du lieu','ten du lieu','ten dataset') for x in norm):continue
        j=i+2
        while j<len(lines) and lines[j].strip().startswith('|'):j+=1
        candidates.append((i,j,hs,norm))
    check(len(candidates)==1,'REGISTRY_TABLE_SCHEMA_UNRESOLVED')
    i,j,hs,norm=candidates[0]
    # Only skip a prior completed T11A entry, not an earlier metadata-only registration.
    existing=[x for x in lines[i+2:j] if re.search(r'mimic.iv.ecg',x,re.I) and 'T11A' in x and 'verified' in x.lower()]
    if existing:return None
    vals=[]
    for x in norm:
        if 'license' in x or 'licence' in x or 'giay phep' in x or 'ban quyen' in x:v='ODbL 1.0'
        elif 'doi' in x:v='10.13026/4nqg-sb35'
        elif 'url' in x or 'link' in x or 'lien ket' in x:v='https://physionet.org/content/mimic-iv-ecg/1.0/'
        elif 'path' in x or 'location' in x or 'folder' in x or 'directory' in x or 'thu muc' in x or 'duong dan' in x:v='raw/MIMIC_IV_ECG_v1.0'
        elif 'version' in x or 'phien ban' in x:v='1.0'
        elif 'project' in x or 'used by' in x or 'du an' in x or x=='dung boi':v='NCHU_5090_A03'
        elif 'date' in x or 'updated' in x or 'ngay' in x or 'cap nhat' in x:v='2026-11-25 (approval)'
        elif 'size' in x or 'byte' in x or 'dung luong' in x or 'kich thuoc' in x:v=('HEAD pending' if total is None else f'{total/1e9:.6f} GB ({total} bytes)' if 'gb' in x else f'{total/2**30:.6f} GiB ({total} bytes)' if 'gib' in x else str(total)+' bytes')
        elif 'access' in x or 'truy cap' in x:v='Open access'
        elif 'status' in x or 'trang thai' in x:v='T11A selected waveforms SHA-256 verified'
        elif 'note' in x or 'comment' in x or 'description' in x or 'scope' in x or 'ghi chu' in x or 'mo ta' in x or 'pham vi' in x:v='T11A earliest per subject; 161352 selected; MACHINE_LABEL; waveform SHA-256 verified'
        elif 'checksum' in x or 'hash' in x or 'kiem tra tong' in x:v='Official SHA256SUMS.txt verified'
        elif x in ('source','nguon','nguon du lieu') and any('dataset' in q or 'data set' in q or q in ('bo du lieu','ten du lieu') for q in norm):v='https://physionet.org/content/mimic-iv-ecg/1.0/'
        elif 'dataset' in x or 'source' in x or 'data set' in x or x in ('name','id','bo du lieu','ten du lieu','ten dataset'):v='MIMIC-IV-ECG v1.0'
        else:raise RuntimeError('T11A_REGISTRY_COLUMN_UNRESOLVED '+repr(hs[len(vals)])+' NORMALIZED='+x+' ALL_HEADERS='+repr(hs))
        vals.append(v)
    row='| '+' | '.join(vals)+' |'
    if row in lines[i+2:j]:return None
    offset=bom+sum(map(len,rawlines[:j]))
    last=rawlines[j-1]
    newline=b'\r\n' if last.endswith(b'\r\n') else b'\n'
    prefix=b'' if last.endswith(b'\n') else newline
    return row,offset,prefix+row.encode('utf-8')+newline

def registry_row(path,total=None):
    edit=registry_edit(path,total)
    return None if edit is None else edit[0]

def preflight(root,raw):
    import torch,wfdb,numpy as np,scipy,sklearn,yaml
    t08,mode=get_pipeline()
    from t09_common import verify_manifest
    check(root.name=='NCHU_5090_A03','PROJECT_ROOT');check(raw.is_dir() and raw.name=='MIMIC_IV_ECG_v1.0' and raw.is_relative_to((root.parent/'Shared_Data/raw').resolve()),'RAW_ROOT_MISSING_OR_ESCAPE')
    check(shutil.which('curl.exe') is not None,'CURL_EXE_MISSING');print('T11A_CURL='+shutil.which('curl.exe'),flush=True)
    check(torch.cuda.is_available(),'CUDA_NOT_AVAILABLE');print('T11A_CUDA='+torch.cuda.get_device_name(0),flush=True)
    cfg=yaml.safe_load(need(root/'configs/t08_extension.yaml').read_text(encoding='utf-8-sig'))
    receipts=t08.gate(root,cfg);verify_manifest(root/'outputs/T08',T08);verify_manifest(root/'outputs/T09',T09)
    old=json.loads(need(root/'outputs/T09/FREEZE_RECEIPT.txt').read_text(encoding='utf-8'))
    check(old['project_id']=='NCHU_5090_A03' and old['step']=='T09','T09_RECEIPT_CONTEXT')
    pinned=0
    for rel,digest in old['hashes'].items():
        if not rel.startswith(('src/t04_','src/t07_','src/t07b_','src/t08_','configs/t04_','configs/t08_','models/T04/','plan/AMENDMENT_A5_','plan/AMENDMENT_A6_','outputs/T05/','outputs/T08/')):continue
        q=(root/rel).resolve();check(q.is_relative_to(root),'T09_RECEIPT_PATH_ESCAPE');pinned+=1
        if rel=='src/t08_extension.py' and not q.exists() and mode!='FROZEN_T08_IMPORT':continue
        check(sha(need(q))==digest,'T09_FROZEN_INPUT_CHANGED '+rel)
    check(pinned>=10,'T09_PIPELINE_RECEIPT_INCOMPLETE');print(f'T11A_T09_FROZEN_RECEIPT_PASS=YES PINNED_FILES={pinned}',flush=True)
    need(root/'plan/AMENDMENT_A7_ROBUSTNESS_MIMIC_SPEC.md');need(root/'src/t04_xresnet1d.py')
    for rel in ('m1.json','m2.json','m3.pt','fold18_scaler.json'):need(root/'models/T04'/rel)
    check((root/'cache/T04/upstream/ecg_ptbxl_benchmarking').is_dir(),'UPSTREAM_CACHE_MISSING')
    for name in ('SHA256SUMS.txt','record_list.csv','machine_measurements.csv'):need(raw/name)
    p=need(root/'outputs/T07b/mimic_earliest_by_subject.csv');rows=read(p,FIELDS);check(len(rows)==161352,'EARLIEST_COUNT')
    selected_paths={r['waveform_path']+'.'+e for r in rows for e in ('hea','dat')}
    jobs=inventory(rows,raw,parse_sums(raw/'SHA256SUMS.txt',selected_paths));check(len(jobs)==322704,'FILE_COUNT')
    selected={r['subject_id']:r for r in rows};metadata_join(raw/'record_list.csv',selected,True);metadata_join(raw/'machine_measurements.csv',selected)
    for r in rows:
        unreadable=bit(r['machine_label_unreadable'])
        if not unreadable:bit(r['af']);bit(r['afl'])
    digital,raw_array,sources=prior_hashes(root);ambiguous=ambiguous_ids(root)
    with (raw/'record_list.csv').open(encoding='utf-8-sig',newline='') as f:
        observed={r['study_id'] for r in csv.DictReader(f) if r['study_id'] in ambiguous}
    check(observed==ambiguous,'AMBIGUOUS_STUDY_ID_NOT_IN_OFFICIAL_RECORD_LIST')
    print(f'T11A_AMBIGUOUS_SELECTED_INTERSECTION={sum(r["selected_study_id"] in ambiguous for r in rows)} GLOBAL_AMBIGUOUS_N=6',flush=True)
    for r in rows:
        if not bit(r['machine_label_unreadable']) and r['selected_study_id'] not in ambiguous:
            a,b=bit(r['af']),bit(r['afl']);check(not(a and b),'UNEXPECTED_BOTH '+r['subject_id']);check(r['category']==('AF_only' if a else 'AFL_only' if b else 'neither'),'CATEGORY_MISMATCH '+r['subject_id'])
    registry=need(raw.parent.parent/'DATA_SOURCE_REGISTRY.md');registry_row(registry)
    print(f'T11A_PREFLIGHT_METADATA_PASS SUBJECTS={len(rows)} FILES={len(jobs)} FREE_BYTES={shutil.disk_usage(raw).free}',flush=True)
    print('T11A_VERSIONS '+json.dumps({'python':sys.version.split()[0],'torch':torch.__version__,'wfdb':wfdb.__version__,'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__}),flush=True)
    pipeline_audit={'mode':mode}
    if mode!='FROZEN_T08_IMPORT':pipeline_audit=validate_fallback(root,raw.parent,t08)
    else:
        model,scaler,logistics=load_models(root)
        for k,m in logistics.items():
            check({'coef','intercept','impute_medians'}<=set(m) and all(np.isfinite(np.asarray(m[x],dtype=float)).all() for x in ('coef','intercept','impute_medians')),'LOGISTIC_SCHEMA '+k)
        del model;torch.cuda.empty_cache();print('T11A_MODEL_LOAD_PREFLIGHT_PASS=YES',flush=True)
    print('T11A_PIPELINE_AUDIT '+json.dumps(pipeline_audit,sort_keys=True),flush=True)
    return rows,jobs,digital,raw_array,sources,ambiguous,registry,pipeline_audit
