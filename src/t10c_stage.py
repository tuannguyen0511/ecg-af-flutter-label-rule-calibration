"""P5 staging only. No test waveform access, no model, no reader release."""
import argparse, csv, hashlib, io, json, os, re, sys, traceback, uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import t10c0_preview as old
import t10c0_hf3 as hf

GROUPS=('G2','G3a','G3b','AF','NEITHER'); COUNTS=(50,50,50,25,25)
SEED=20261128
PIN_HF3='75a8988ca32de8dd738b41526b781445a0b5c51c038409e7c5b2331ee00ed6d2'
SOURCE_PINS={'t10c0_preview.py':'2ab5ceb1376c26a8b839a53c2d68b9b415edf20286b26890eb272919720c4925','t10c0_hf2.py':'69d487b3896280b1aae9811c3c5300787b97d6cf5dc41dee013a3a8042b39a5d','t10c0_hf3.py':'1431a57e75b8526555d2de205fb855db3a5ae2d124ed6be2b7704f7576cbb742'}
CODE_RE=re.compile(r'[23456789ABCDEFGHJKLMNPQRSTUVWXYZ]{6}\Z')
ALPHABET=np.array(list('23456789ABCDEFGHJKLMNPQRSTUVWXYZ'))
KEYCOLS=['code','record_id','group','batch_1']
QCOLS=['code','status','required_height_mm','available_height_mm','min_label_trace_clearance_mm','min_row_trace_clearance_mm','waveform_segments','waveform_points','clipping','row_overlap','label_overlap','max_coordinate_error_mm','reason']
class RecordError(RuntimeError):pass

def req(ok,msg):
    if not ok:raise RuntimeError('T10C_'+msg)
def log(*args):print(*args,flush=True)
def sha(p):return old.sha(p)
def blobsha(b):return hashlib.sha256(b).hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def jblob(v):return (json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
def cblob(rows,cols):
    f=io.StringIO(newline='');w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore',lineterminator='\n');w.writeheader();w.writerows(rows);return f.getvalue().encode()
def write_once(p,b):
    if p.exists():req(p.is_file() and p.resolve()==p.absolute() and p.read_bytes()==b,'IMMUTABLE_CONFLICT '+str(p));return
    with p.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
def atomic(p,b):
    tmp=p.with_name(p.name+'.tmp_'+uuid.uuid4().hex)
    write_once(tmp,b);os.replace(tmp,p)
def safe(base,rel):return old.safe(base,rel)
def verify_manifest(folder,pin=None):
    m=folder/'MANIFEST.sha256';req(m.is_file() and m.resolve()==m.absolute(),'MANIFEST_MISSING '+str(folder));h=sha(m);req(pin is None or h==pin,'MANIFEST_PIN '+str(folder)); snap={m:h}
    for line in m.read_text(encoding='utf-8-sig').splitlines():
        z=re.fullmatch(r'([0-9a-fA-F]{64})\s+\*?(.+)',line);req(z,'MANIFEST_FORMAT');p=safe(folder,z[2].replace('\\','/'));req(p not in snap and p.is_file() and sha(p)==z[1].lower(),'MANIFEST_MEMBER '+str(p));snap[p]=z[1].lower()
    req(len(snap)>1,'MANIFEST_EMPTY');return snap

def group_for(r,role):
    b=old.batch(r['batch_1']);c=r['category_v2']
    if role=='calibration':
        if c=='AFL_only' and 1<=b<=10:return 'G2'
        if c=='AF_only':return 'AF'
        if c=='neither' and 1<=b<=10:return 'NEITHER'
    elif role=='audit' and c=='AFL_only':
        if 13<=b<=18:return 'G3a'
        if 19<=b<=21:return 'G3b'
    return None

def make_sample(cal,audit,split):
    ss=old.unique(split);cc=old.unique(cal);aa=old.unique(audit)
    test={k for k,v in ss.items() if v['split_a4']=='test'}
    req(not(set(cc)&set(aa)) and not((set(cc)|set(aa))&test),'SCORE_SCOPE_OVERLAP')
    pools={g:[] for g in GROUPS}
    for role,rr in [('calibration',cc),('audit',aa)]:
        for rid,r in rr.items():
            req(rid in ss,'SCORE_ID_NOT_IN_SPLIT');m=ss[rid]
            req((m['split_a4']=='calibration') if role=='calibration' else (m['split_a4'] not in ('calibration','test') and m['set_type']!='a4_primary'),'ROLE_MISMATCH')
            b=old.batch(r['batch_1']);match=old.RID.fullmatch(rid)
            req(match and int(match[1])==b and old.batch(m['batch_1'])==b and m['category_v2']==r['category_v2'],'SCORE_METADATA_MISMATCH')
            g=group_for(r,role)
            if g:pools[g].append(rid)
    rng=np.random.default_rng(SEED);selected=[]
    for g,n in zip(GROUPS,COUNTS):
        p=sorted(pools[g]);req(len(p)>=n,'INSUFFICIENT_GROUP '+g)
        for i in rng.choice(len(p),size=n,replace=False):
            rid=p[int(i)];selected.append(dict(record_id=rid,group=g,batch_1=f"{old.batch(ss[rid]['batch_1']):02d}"))
    selected=[selected[int(i)] for i in rng.permutation(len(selected))];used=set()
    for row in selected:
        while True:
            code=''.join(rng.choice(ALPHABET,size=6).tolist())
            if code not in used:break
        used.add(code);row['code']=code
    validate_sample(selected,ss);return selected,{g:len(pools[g]) for g in GROUPS}

def validate_sample(selected,ss):
    req(len(selected)==200 and len({r['record_id'] for r in selected})==200 and len({r['code'] for r in selected})==200,'SAMPLE_UNIQUENESS')
    req(Counter(r['group'] for r in selected)==dict(zip(GROUPS,COUNTS)),'GROUP_COUNTS')
    for r in selected:
        rid=r['record_id'];req(CODE_RE.fullmatch(r['code']) and rid in ss,'CODE_OR_ID');m=ss[rid];role='calibration' if r['group'] in ('G2','AF','NEITHER') else 'audit'
        req(m['split_a4']!='test' and ((m['split_a4']=='calibration') if role=='calibration' else (m['split_a4'] not in ('calibration','test') and m['set_type']!='a4_primary')),'FORBIDDEN_SAMPLE')
        req(group_for(m,role)==r['group'] and old.batch(m['batch_1'])==old.batch(r['batch_1']),'GROUP_DRIFT')
        req(not(m['category_v2']=='neither' and old.batch(m['batch_1'])>=22),'PREVIEW_OVERLAP')

def read_signal(raw,rid,allowed,test,wfdb):
    # Mandatory guard before any path/header/waveform access.
    req(rid in allowed and rid not in test and old.RID.fullmatch(rid),'UNAUTHORIZED_WAVEFORM')
    p=safe(raw,rid)
    for ext in ('.hea','.mat'):
        q=p.with_suffix(ext)
        if not q.is_file() or q.resolve()!=q.absolute():raise RecordError('RAW_FILE_MISSING_OR_ALIAS '+ext)
    try:h=wfdb.rdheader(str(p))
    except Exception as e:raise RecordError('HEADER_UNREADABLE '+type(e).__name__) from e
    if not h.file_name or any(z!=p.name+'.mat' for z in h.file_name):raise RecordError('HEADER_FILE_SCOPE')
    if h.fs!=500 or h.n_sig!=12 or h.sig_len!=5000:raise RecordError('HEADER_GEOMETRY')
    try:r=wfdb.rdrecord(str(p),physical=True)
    except Exception as e:raise RecordError('WAVEFORM_UNREADABLE '+type(e).__name__) from e
    a=np.asarray(r.p_signal,dtype=np.float64)
    if a.shape!=(5000,12) or not np.isfinite(a).all():raise RecordError('SHAPE_OR_NONFINITE')
    names=[str(n).strip().upper() for n in r.sig_name];expected=[n.upper() for n in old.LEADS]
    if len(names)!=12 or set(names)!=set(expected):raise RecordError('LEAD_ORDER')
    idx=[names.index(n) for n in expected];f={'mv':1.,'uv':.001,'v':1000.}
    units=[str(r.units[j]).strip().lower().replace('μ','u').replace('µ','u') for j in idx]
    if not all(u in f for u in units):raise RecordError('UNSUPPORTED_UNIT')
    a=a[:,idx]*np.array([f[u] for u in units]);req(np.isfinite(a).all(),'UNIT_CONVERSION_NONFINITE');return a

def render_case(a,code,work):
    req(CODE_RE.fullmatch(code),'INVALID_CODE');footer=old.FOOTER
    # HF3 geometry unchanged; only the generic footer changes to the blind code.
    old.FOOTER='{} | 25 mm/s | 10 mm/mV | 500 Hz | unfiltered'
    fig=None
    try:
        with matplotlib.rc_context({'savefig.bbox':None,'savefig.pad_inches':0,'pdf.fonttype':42,'pdf.use14corefonts':False,'path.simplify':False}):
            fig,info=hf.figure(a,code)
            texts=[t.get_text() for t in fig.axes[0].texts]
            req(texts==[l for r in old.LAYOUT for l in r]+[old.FOOTER.format(code)],'BLIND_TEXT_SCOPE')
            png=work/(code+'.png');pdf=work/(code+'.pdf')
            fig.savefig(png,dpi=old.DPI,bbox_inches=None,pad_inches=0,metadata={'Software':'ECG renderer'})
            fig.savefig(pdf,bbox_inches=None,pad_inches=0,metadata={'Title':'ECG '+code,'Author':'','Subject':'','Keywords':'','Creator':'ECG renderer','CreationDate':None,'ModDate':None})
            with Image.open(png) as im:
                req(np.max(np.abs(np.array(im.size)-np.array(old.PAGE)*old.DPI/25.4))<=1,'PNG_SIZE')
                req(all(abs(x-old.DPI)<.1 for x in im.info.get('dpi',(0,0))) and set(im.info)<={'Software','dpi'},'PNG_METADATA')
                im.verify()
        info['case']=1;info['pdf_page']=1
        audit=hf.pdf_verify(pdf,[(code,a)],[info])[0]
        info.pop('case');info.pop('pdf_page');audit.pop('case');audit.pop('prior_hf2_translation_residual_mm')
        req(info['waveform_points']==25000 and info['waveform_segments']==14 and audit['points']==25000 and audit['pulses']==5,'SAMPLE_COUNTS')
        info['status']='PASS';return info,audit
    finally:
        old.FOOTER=footer
        if fig is not None:plt.close(fig)

def verify_case(p,code,locksha):
    req(p.is_dir() and p.resolve()==p.absolute(),'UNSAFE_CASE_DIR');r=json.loads((p/'receipt.json').read_text(encoding='utf-8'))
    req(r['code']==code and r['selection_lock_sha256']==locksha,'CASE_LOCK_MISMATCH')
    req(set(x.name for x in p.iterdir())==set(r['files'])|{'receipt.json'},'CASE_FILE_SET')
    for f,h in r['files'].items():req(sha(safe(p,f))==h,'CASE_HASH_MISMATCH')
    g=json.loads((p/'geometry.json').read_text(encoding='utf-8'));req(g['status']==r['status'] and r['status'] in ('PASS','BLOCKED_LAYOUT','READ_FAILED','REVIEW_REQUIRED'),'CASE_STATUS_MISMATCH')
    if r['status']=='PASS':
        req(set(r['files'])=={code+'.png',code+'.pdf','geometry.json','pdf_vector.json'},'PASS_FILE_SET');req(g['waveform_segments']==14 and g['waveform_points']==25000 and g['clipping']==g['row_overlap']==g['label_overlap']==0 and g['min_label_trace_clearance_mm']>=1 and g['min_row_trace_clearance_mm']>0,'PASS_GEOMETRY_DRIFT')
        v=json.loads((p/'pdf_vector.json').read_text(encoding='utf-8'));req(v['status']=='PASS' and v['points']==25000 and v['pulses']==5,'VECTOR_STATUS');g['max_coordinate_error_mm']=v['max_coordinate_error_mm']
    else:req(set(r['files'])=={'geometry.json'},'FAILED_FILE_SET')
    return dict(code=code,**g)

def case_run(raw,row,allowed,test,wfdb,out,locksha):
    code=row['code'];req(row['record_id'] in allowed and row['record_id'] not in test and CODE_RE.fullmatch(code),'CASE_SCOPE');final=out/'staging'/code
    if final.exists():return verify_case(final,code,locksha),True
    work=out/'work'/('case_'+code+'_'+uuid.uuid4().hex);work.mkdir()
    try:
        a=read_signal(raw,row['record_id'],allowed,test,wfdb)
        signalhash=blobsha(np.ascontiguousarray(a,dtype='<f8').tobytes())
        try:g,v=render_case(a,code,work)
        except hf.LayoutBlocked as e:g={'status':'BLOCKED_LAYOUT','reason':str(e)};v=None
    except RecordError as e:g={'status':'READ_FAILED','reason':str(e)};v=None;signalhash=None
    except Exception as e:
        # Do not accept any partial PNG/PDF. Preserve diagnostic work separately.
        log('T10C_CASE_ERROR',code,type(e).__name__,str(e));g={'status':'REVIEW_REQUIRED','reason':type(e).__name__+': '+str(e)};v=None;signalhash=None
    if g['status']!='PASS' and any(work.iterdir()):
        # Keep partial files privately, never in accepted case directories.
        work.rename(out/'work'/('partial_'+code+'_'+uuid.uuid4().hex));work=out/'work'/('case_'+code+'_'+uuid.uuid4().hex);work.mkdir()
    write_once(work/'geometry.json',jblob(g))
    if v is not None:write_once(work/'pdf_vector.json',jblob(v))
    files={p.name:sha(p) for p in work.iterdir()}
    write_once(work/'receipt.json',jblob(dict(code=code,status=g['status'],selection_lock_sha256=locksha,waveform_mV_sha256=signalhash,files=files)))
    req(not final.exists(),'CASE_CONCURRENT_WRITE');work.rename(final);return verify_case(final,code,locksha),False

def run(root):
    import wfdb
    req(root.name=='NCHU_5090_A03','ROOT');out=root/'outputs/T10C';report=root/'reports/NCHU_5090_A03-T10C_REPORT.md'
    for p in (root/'outputs',root/'reports',root/'src',root/'configs',root/'tests'):req(p.is_dir() and p.resolve()==p.absolute(),'UNSAFE_PARENT '+str(p))
    req(not (out/'reader_package.zip').exists() and not (out/'reader_package').exists() and not (root/'release/A03_repro_bundle').exists(),'RELEASE_EXISTS_STOP')
    req(not (out/'MANIFEST.sha256').exists(),'STAGE_ALREADY_COMPLETE_USE_REVIEW')
    cfg=root/'configs/t10c.yaml';c=json.loads(cfg.read_text(encoding='utf-8'));req(c['seed']==SEED and c['groups']==list(GROUPS) and c['counts']==list(COUNTS) and c['release_authorized'] is False and c['renderer']=='T10C0_HF3','CONFIG_DRIFT')
    snap=old.frozen(root);snap.update(verify_manifest(root/'outputs/T10C0/HF3',PIN_HF3));snap.update(verify_manifest(root/'outputs/T10C0',hf.PIN_OLD));snap.update(verify_manifest(root/'outputs/T10C0/HF2',hf.PIN_HF2))
    for n,h in SOURCE_PINS.items():p=root/'src'/n;req(sha(p)==h,'RENDERER_SOURCE_DRIFT '+n);snap[p]=h
    for p in (cfg,root/'src/t10c_stage.py',root/'tests/test_t10c_stage.py'):snap[p]=sha(p)
    f=root/'outputs/T04';calp=f/'scores_lsas_calibration.csv';req(calp in snap,'CALIBRATION_NOT_FROZEN');cols=('record_id','batch_1','category_v2');cal=old.rows(calp,cols);aud=old.rows(f/'scores_lsas_audit.csv',cols);split=old.rows(f/'a4_split_manifest.csv',cols+('split_a4','set_type'))
    req((len(cal),len(aud),len(split))==(4895,33089,42879),'INPUT_COUNT_DRIFT');ss=old.unique(split);test={k for k,v in ss.items() if v['split_a4']=='test'};req(len(test)==4895,'TEST_COUNT')
    selected,pools=make_sample(cal,aud,split);selected2,pools2=make_sample(cal,aud,split);req(selected==selected2 and pools==pools2,'SAMPLE_DETERMINISM');allowed={r['record_id'] for r in selected};req(not(allowed&test),'TEST_OVERLAP')
    raw=root.parent/'Shared_Data/raw/LSAS-ECG_ecg-arrhythmia_v1.0.0';req(raw.is_dir() and raw.resolve()==raw.absolute(),'RAW_ROOT')
    if out.exists():req(out.is_dir() and out.resolve()==out.absolute(),'UNSAFE_OUTPUT')
    else:out.mkdir()
    for n in ('private','quality_control','staging','work'):
        p=out/n;p.mkdir(exist_ok=True);req(p.is_dir() and p.resolve()==p.absolute(),'UNSAFE_STAGE_DIR')
    key=out/'private/key_DO_NOT_SHARE.csv';kb=cblob(selected,KEYCOLS)
    lock=out/'private/SELECTION_LOCK.json';lockdata=dict(seed=SEED,counts=dict(zip(GROUPS,COUNTS)),candidate_counts=pools,ordering='record_id_lexicographic; draw groups in protocol order then shuffle then generate codes',key_sha256=blobsha(kb),test_ids_sha256=blobsha(('\n'.join(sorted(test))+'\n').encode()),dependencies={p.relative_to(root).as_posix():h for p,h in snap.items()},environment={'python':sys.version,'numpy':np.__version__,'matplotlib':matplotlib.__version__,'wfdb':wfdb.__version__})
    if lock.exists():
        existing=json.loads(lock.read_text(encoding='utf-8'));req({k:v for k,v in existing.items() if k!='utc'}==lockdata and key.is_file() and key.read_bytes()==kb,'SELECTION_LOCK_DRIFT')
    else:
        req(not any((out/'staging').iterdir()) and not any((out/'work').iterdir()),'STAGING_WITHOUT_LOCK');write_once(key,kb);write_once(lock,jblob(dict(lockdata,utc=utc())))
    locksha=sha(lock);log('T10C_SELECTION_LOCK_PASS',locksha,'GROUP_COUNTS='+str(dict(zip(GROUPS,COUNTS))),'POOLS='+str(pools),'A4_TEST_OVERLAP=0 PREVIEW_OVERLAP=0')
    log('T10C_PREFLIGHT_PASS N=200 NO_MODEL=YES TEST_WAVEFORMS_READ=0')
    results=[];reused=0
    for i,row in enumerate(selected,1):
        r,reuse=case_run(raw,row,allowed,test,wfdb,out,locksha);results.append(r);reused+=reuse
        log('T10C_CASE',i,'/200',row['code'],r['status'],'REUSED='+str(int(reuse)),r.get('reason',''))
    qc=out/'quality_control';counts=Counter(r['status'] for r in results);failed=[r for r in results if r['status']!='PASS'];req(len(results)==200 and {p.name for p in (out/'staging').iterdir()}=={r['code'] for r in selected},'RESULT_COUNT');req(all(sha(p)==h for p,h in snap.items()) and sha(lock)==locksha and sha(key)==blobsha(kb),'FROZEN_DRIFT')
    write_once(qc/'case_audit.csv',cblob(results,QCOLS));write_once(qc/'failed_cases.csv',cblob(failed,QCOLS));write_once(qc/'geometry_audit.json',jblob(results))
    write_once(qc/'pdf_vector_audit.json',jblob([dict(code=r['code'],**json.loads((out/'staging'/r['code']/'pdf_vector.json').read_text())) for r in results if r['status']=='PASS']))
    write_once(qc/'rendering_revision_log.csv',cblob([dict(code=r['code'],revision='HF3',status=r['status']) for r in results],['code','revision','status']))
    # Stage receipt excludes work/ (partial files are private and not accepted deliverables).
    files=sorted(p for p in out.rglob('*') if p.is_file() and 'work' not in p.relative_to(out).parts and p.name!='MANIFEST.sha256');manifest=''.join(f'{sha(p)}  {p.relative_to(out).as_posix()}\n' for p in files).encode();
    text=f'# T10C P5 rendering staging\n\nSelection lock SHA-256: {locksha}\n\nCounts: {dict(counts)}\n\nManifest SHA-256: {blobsha(manifest)}\n\nHF3 geometry, blind code footer, no filtering beyond per-lead median. All 200 selected IDs retained. No A4 test waveform access. No reader ZIP or P7 release created. Visual review and any case-specific fixes pending.\n'
    write_once(report,text.encode());write_once(out/'MANIFEST.sha256',manifest);log('T10C_MANIFEST_SHA256',sha(out/'MANIFEST.sha256'));log('T10C_STAGE_COMPLETE',f'PROCESSED=200 PASS={counts["PASS"]} FAILED={len(failed)} REUSED={reused} TEST_WAVEFORMS_READ=0 FROZEN_UNCHANGED=YES READER_RELEASE=BLOCKED P7=DEFERRED');return 0

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',required=True);args=p.parse_args()
    try:sys.exit(run(Path(args.project_root).resolve()))
    except Exception:traceback.print_exc();log('T10C_FAIL PARTIAL_OUTPUT_PRESERVED=YES');sys.exit(2)
