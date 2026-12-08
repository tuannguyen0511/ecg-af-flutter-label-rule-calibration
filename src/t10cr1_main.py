"""Director-authorized P5 R1; immutable old staging; fail closed before reader release."""
import argparse,csv,hashlib,json,os,re,shutil,sys,traceback,zipfile
from collections import Counter
from pathlib import Path
import numpy as np
import t10c_stage as s
import t10c_repair_inspect as ins
import t10c0_preview as old
import t10cr1_render as r
from t10cr1_reference import PINS as INDEPENDENT_PINS

INS='8e2e213a2e0acb6b781879716b1da05f3504dd071459c925ab7711e61854e09e'
LOCK=ins.LOCK; PIN=ins.PIN; READ=ins.READ
req=r.req
PROGRESS={'preserved':0,'single':0,'tall':0,'SNBPH4':'NOT_PROCESSED','preflight':False}

def read_json(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write_json(p,z):s.write_once(p,s.jblob(z))
def snapshot_tree(folder):
    files=[p for p in folder.rglob('*') if p.is_file()];req(all(p.resolve()==p.absolute() for p in files),'OLD_TREE_ALIAS');return {p:s.sha(p) for p in files}
def same(snap):return all(p.is_file() and s.sha(p)==h for p,h in snap.items())

def preflight(root):
    req(root.name=='NCHU_5090_A03','ROOT');stage=root/'outputs/T10C';out=root/'outputs/T10C_R1';rep=root/'reports/NCHU_5090_A03-T10C-R1_REPORT.md'
    req(not out.exists() and not rep.exists(),'R1_OUTPUT_EXISTS_STOP');req(not (stage/'reader_package').exists() and not (stage/'reader_package.zip').exists(),'OLD_RELEASE_EXISTS')
    for p in (root/'src',root/'tests',root/'outputs',root/'reports',stage):req(p.is_dir() and p.resolve()==p.absolute(),'UNSAFE_PARENT')
    snap=s.verify_manifest(stage,PIN);snap.update(s.verify_manifest(stage/'repair_inspection',INS));snap.update(old.frozen(root))
    lock=stage/'private/SELECTION_LOCK.json';key=stage/'private/key_DO_NOT_SHARE.csv';req(s.sha(lock)==LOCK,'LOCK_PIN');lk=read_json(lock);req(s.sha(key)==lk['key_sha256'],'KEY_PIN')
    for rel,h in lk['dependencies'].items():p=s.safe(root,rel);req(p.is_file() and s.sha(p)==h,'DEPENDENCY_DRIFT '+rel);snap[p]=h
    for p in (root/'reports/NCHU_5090_A03-T10C_REPORT.md',root/'src/t10c_repair_inspect.py',root/'tests/test_t10c_repair_inspect.py'):req(p.is_file(),'MISSING '+p.name);snap[p]=s.sha(p)
    selected=old.rows(key,s.KEYCOLS);ss=old.unique(old.rows(root/'outputs/T04/a4_split_manifest.csv',('record_id','batch_1','category_v2','split_a4','set_type')));s.validate_sample(selected,ss)
    test={k for k,v in ss.items() if v['split_a4']=='test'};req(len(test)==4895 and s.blobsha(('\n'.join(sorted(test))+'\n').encode())==lk['test_ids_sha256'],'TEST_LOCK')
    failed=old.rows(stage/'quality_control/failed_cases.csv',('code','status','reason'));req(len(failed)==29 and {x['code'] for x in failed}==set(ins.BLOCKS)|{READ},'FAILED_SET')
    layout=read_json(stage/'repair_inspection/layout_detail.json');lm={z['code']:z for z in layout};req(len(layout)==len(lm)==28 and set(lm)==set(ins.BLOCKS),'INSPECT_LAYOUT_SET');req(sum(z['envelope_only_mm']<=196+1e-8 for z in layout)==15,'CANDIDATE_COUNT')
    diag=read_json(stage/'repair_inspection/read_diagnostic.json');req(diag['code']==READ and diag['raw_files_unchanged'],'INSPECT_READ_RECEIPT')
    for x in selected:
        c=x['code'];g=s.verify_case(stage/'staging'/c,c,LOCK);expected='BLOCKED_LAYOUT' if c in ins.BLOCKS else 'READ_FAILED' if c==READ else 'PASS';req(g['status']==expected,'ORIGINAL_STATUS '+c)
    req(set(INDEPENDENT_PINS)=={z['code'] for z in selected}-set(ins.BLOCKS)-{READ},'INDEPENDENT_CODE_SET')
    for c,(ph,dh) in INDEPENDENT_PINS.items():
        p=stage/'staging'/c;req(s.sha(p/(c+'.png'))==ph and s.sha(p/(c+'.pdf'))==dh,'INDEPENDENT_HASH_MISMATCH '+c)
    req({p.name for p in (stage/'staging').iterdir()}=={x['code'] for x in selected},'STAGE_CODE_SET')
    allowed={x['record_id'] for x in selected if x['code'] in set(ins.BLOCKS)|{READ}};req(len(allowed)==29 and not allowed&test,'WAVEFORM_SCOPE');raw=root.parent/'Shared_Data/raw/LSAS-ECG_ecg-arrhythmia_v1.0.0';req(raw.is_dir() and raw.resolve()==raw.absolute(),'RAW_ROOT')
    snap.update(snapshot_tree(stage));print('T10C_R1_PREFLIGHT_PASS LOCKED=200 PRESERVED=171 REPAIR=29 CANDIDATES=15 TEST_WAVEFORMS_READ=0',flush=True)
    return stage,out,rep,snap,selected,test,allowed,raw,lm,diag

def finite_v6(raw,rid,allowed,test,wfdb,diag,diagnostic_path):
    req(rid in allowed and rid not in test and old.RID.fullmatch(rid),'UNAUTHORIZED_WAVEFORM');p=s.safe(raw,rid)
    for ext,z in diag['files'].items():q=p.with_suffix(ext);req(q.is_file() and q.resolve()==q.absolute() and s.sha(q)==z['sha256'],'SNBPH4_RAW_DRIFT')
    h=wfdb.rdheader(str(p));req(h.file_name and all(v==p.name+'.mat' for v in h.file_name) and h.fs==500 and h.sig_len==5000 and h.n_sig==12,'SNBPH4_HEADER')
    ph=wfdb.rdrecord(str(p),physical=True);dg=wfdb.rdrecord(str(p),physical=False);a=np.asarray(ph.p_signal,float);d=np.asarray(dg.d_signal);names=[str(n).strip().upper() for n in ph.sig_name];expected=[n.upper() for n in old.LEADS];req(a.shape==d.shape==(5000,12) and len(names)==12 and set(names)==set(expected) and names==[str(n).strip().upper() for n in dg.sig_name],'SNBPH4_SHAPE_LEADS')
    j=names.index('V6');v=a[:,j];dv=d[:,j];fmt=str(h.fmt[j]);sentinels={'16':-32768,'61':-32768,'160':-32768,'80':-128,'212':-2048,'24':-8388608,'32':-2147483648,'310':-512,'311':-512,'508':-128,'516':-32768,'524':-8388608};req(fmt in sentinels,'SNBPH4_UNKNOWN_FORMAT');sent=sentinels[fmt];sentpos=np.flatnonzero(dv==sent);nanpos=np.flatnonzero(np.isnan(v));mn=int(dv.min());mx=int(dv.max());finite=v[np.isfinite(v)];req(len(finite)>0,'SNBPH4_ALL_MISSING')
    z=dict(code=READ,fmt=[str(q) for q in h.fmt],gain=[float(q) for q in h.adc_gain],baseline=[int(q) for q in h.baseline],units=list(h.units),lead_names=list(h.sig_name),v6_sentinel=sent,sentinel_count=len(sentpos),sentinel_positions=sentpos.tolist(),nan_positions=nanpos.tolist(),digital_min=mn,digital_max=mx,digital_min_positions=np.flatnonzero(dv==mn).tolist(),digital_max_positions=np.flatnonzero(dv==mx).tolist(),physical_finite_min=float(finite.min()),physical_finite_max=float(finite.max()),physical_min_positions=np.flatnonzero(v==finite.min()).tolist(),physical_max_positions=np.flatnonzero(v==finite.max()).tolist(),display_v6_fully_finite=bool(np.isfinite(v[3750:]).all()),display_v6_min=float(np.min(v[3750:])) if np.isfinite(v[3750:]).all() else None,display_v6_max=float(np.max(v[3750:])) if np.isfinite(v[3750:]).all() else None)
    write_json(diagnostic_path,z);print('T10C_R1_SNBPH4_DIAGNOSTIC',json.dumps(z,allow_nan=False),flush=True)
    req(all(s.sha(p.with_suffix(ext))==x['sha256'] for ext,x in diag['files'].items()),'SNBPH4_RAW_DRIFT_AFTER_READ')
    if not z['display_v6_fully_finite']:return None,z
    req(np.array_equal(sentpos,nanpos) and len(nanpos)==105 and np.isfinite(np.delete(a,j,axis=1)).all() and not np.isinf(v).any(),'SNBPH4_MISSING_PATTERN_DRIFT')
    idx=[names.index(n) for n in expected];f={'mv':1.,'uv':.001,'v':1000.};units=[str(ph.units[k]).strip().lower().replace('μ','u').replace('µ','u') for k in idx];req(all(q in f for q in units),'SNBPH4_UNIT');a=a[:,idx]*np.array([f[q] for q in units]);z['finite_median_mV']=float(np.median(a[np.isfinite(a[:,11]),11]));return a,z

def preserved_qc(folder,code):
    png=folder/(code+'.png');pdf=folder/(code+'.pdf');g=read_json(folder/'geometry.json');sizes,paths=r.pdf_pages(pdf);req(len(paths)==1 and np.allclose(sizes[0],[297,210],atol=1e-4,rtol=0),'PRESERVED_PAGE');pp,ww=paths[0];req(len(pp)==5 and len(ww)==14,'PRESERVED_PATH_COUNT')
    k=0
    for i,(row,z,pulse) in enumerate(zip(old.LAYOUT,g['rows'],pp)):
        y=z['baseline_mm'];req(np.max(np.abs(pulse-(r.PULSE+[0,y])))<=1e-5,'PRESERVED_PULSE');rowpaths=[]
        for j,l in enumerate(row):
            a=ww[k];k+=1;lo=j*1250 if i<3 else 0;hi=lo+(1250 if i<3 else 5000);req(len(a)==hi-lo and np.max(np.abs(a[:,0]-(25+np.arange(lo,hi)/20)))<=1e-5,'PRESERVED_TIME');req(a[:,1].min()>=z['trace_min_mm']-1e-5 and a[:,1].max()<=z['trace_max_mm']+1e-5,'PRESERVED_ENVELOPE');rowpaths.append(a)
        req(min(a[:,1].min() for a in rowpaths+[pulse])-r.PAD>=r.LOW-1e-5 and max(a[:,1].max() for a in rowpaths+[pulse])+r.PAD<=z['label_bottom_mm']-1+1e-5,'PRESERVED_GEOMETRY')
    e=dict(waves=ww,pulses=pp,labels=[l for row in old.LAYOUT for l in row],footer=r.footer(code),height=210);v=r.pdf_check(pdf,[e],code);req(v['points']==25000 and v['pulses']==5,'PRESERVED_TOTAL');q=r.raster_check(png,pdf,dpi=100)
    return dict(status='PASS',mode='preserved',height_mm=210,print_pages=1,screen_vector=v,print_vector=v,raster_match=q,print_raster_match=q)

def priority(selected):
    counts=Counter();first=[];rest=[]
    for i,z in enumerate(selected,1):
        counts[z['group']]+=1;row=dict(reading_order=i,code=z['code'],reading='',confidence='',comment='');(first if counts[z['group']]<=15 else rest).append(row)
    req(len(first)==75 and len(rest)==125 and len({z['code'] for z in first+rest})==200,'A9_SUBSET');return first,rest

README='''ECG reader package\n\nRead each ECG independently, in the supplied reading order. Each code identifies one ECG; use only its image or equivalent print PDF. Do not use external metadata.\n\nSelect one reading: AF, AFL, OTHER, or UNCERTAIN. Record confidence: 1 (low), 2 (moderate), or 3 (high). An optional comment may describe uncertainty or signal quality. UNCERTAIN is allowed.\n\nImages contain a 3 x 4 sequential 12-lead layout and 10 s rhythm strips II and V1. Paper speed 25 mm/s; gain 10 mm/mV; 1-mV calibration pulses; 500 Hz; unfiltered, median-centered display. Some images are taller because of large signal amplitude only. Print PDFs may span multiple consecutive A4 landscape pages; print at Actual Size (100%), not Fit to Page. Read all pages for the same code before recording one response.\n\nUse reader_sheet.csv for the complete set, or reader_sheet_part1.csv followed by reader_sheet_part2.csv if reading in two parts. Do not enter duplicate responses.\n'''
COLS=['reading_order','code','reading','confidence','comment']
def build_release(out,stage,selected,results):
    req(len(results)==200 and all(z['status']=='PASS' for z in results),'RELEASE_GATE');dest=out/'reader_package';dest.mkdir();(dest/'print').mkdir();first,rest=priority(selected);full=sorted(first+rest,key=lambda z:z['reading_order']);keymap={z['code']:z for z in selected}
    for z in results:
        c=z['code'];src=stage/'staging'/c if z['mode']=='preserved' else out/'repairs'/c
        for ext,target in [('.png',dest/(c+'.png')),('.pdf',dest/'print'/(c+'.pdf'))]:shutil.copyfile(src/(c+ext),target);req(s.sha(target)==s.sha(src/(c+ext)),'COPY_HASH')
    for name,rows in [('reader_sheet.csv',full),('reader_sheet_part1.csv',first),('reader_sheet_part2.csv',rest)]:s.write_once(dest/name,s.cblob(rows,COLS));req(all(set(z)==set(COLS) and z['code'] in keymap for z in rows),'SHEET_LEAK')
    s.write_once(dest/'README_reader.txt',README.encode());s.write_once(out/'private/A9_membership.csv',s.cblob([dict(code=z['code'],reading_order=z['reading_order'],part=1 if z in first else 2,group=keymap[z['code']]['group']) for z in full],['code','reading_order','part','group']))
    codes=set(keymap);expected={c+'.png' for c in codes}|{'print/'+c+'.pdf' for c in codes}|{'reader_sheet.csv','reader_sheet_part1.csv','reader_sheet_part2.csv','README_reader.txt'};actual={p.relative_to(dest).as_posix() for p in dest.rglob('*') if p.is_file()};req(actual==expected,'READER_FILE_SET')
    # Exact output text whitelists in pdf_check and generated sheets; no private fields or IDs in public text.
    for name in expected:
        if name.endswith(('.csv','.txt')):
            t=(dest/name).read_text();req(not any(z['record_id'] in t or Path(z['record_id']).name in t for z in selected),'READER_ID_LEAK');req(not re.search(r'\b(?:G2|G3a|G3b|NEITHER|AFL_only|AF_only|batch_1|record_id)\b',t,re.I) if not name.endswith('.csv') else True,'READER_GROUP_LEAK')
    # Fixed ZIP metadata, exact allowlist, no private files. Stage in .tmp until verified.
    zp=out/'reader_package.zip.tmp'
    with zipfile.ZipFile(zp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as zz:
        for n in sorted(expected):info=zipfile.ZipInfo(n,date_time=(2026,11,30,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;zz.writestr(info,(dest/n).read_bytes())
    with zipfile.ZipFile(zp) as zz:
        req(set(zz.namelist())==expected and len(zz.namelist())==len(expected) and zz.testzip() is None,'READER_ZIP_INTEGRITY');req(all(hashlib.sha256(zz.read(n)).hexdigest()==s.sha(dest/n) for n in expected),'READER_ZIP_HASH')
    return zp

def run(root):
    import wfdb,pypdfium2
    stage,out,rep,snap,selected,test,allowed,raw,lm,diag=preflight(root);PROGRESS['preflight']=True;out.mkdir();(out/'repairs').mkdir();(out/'private').mkdir();(out/'quality_control').mkdir();(out/'repeat').mkdir()
    shutil.copyfile(stage/'private/key_DO_NOT_SHARE.csv',out/'private/key_DO_NOT_SHARE.csv');shutil.copyfile(stage/'private/SELECTION_LOCK.json',out/'private/SELECTION_LOCK.json')
    results=[];sn='NOT_PROCESSED'
    for i,z in enumerate(selected,1):
        c=z['code'];rid=z['record_id'];result=None
        if c not in set(ins.BLOCKS)|{READ}:result=preserved_qc(stage/'staging'/c,c)
        else:
            if c==READ:
                a,d=finite_v6(raw,rid,allowed,test,wfdb,diag,out/'private/SNBPH4_diagnostic.json');sn='BLOCKED_NONFINITE_DISPLAY' if a is None else 'FINITE_V6_DISPLAY'
                if a is None:result=dict(status='BLOCKED',mode='SNBPH4',reason=sn)
                else:write_json(out/'private/SNBPH4_finite_median.json',d)
            else:
                a=s.read_signal(raw,rid,allowed,test,wfdb);rec=read_json(stage/'staging'/c/'receipt.json');req(s.blobsha(np.ascontiguousarray(a,dtype='<f8').tobytes())==rec['waveform_mV_sha256'],'WAVEFORM_HASH_DRIFT '+c);m=ins.metrics(a);req(abs(m['required_height_mm']-lm[c]['required_height_mm'])<1e-6 and abs(m['envelope_only_mm']-lm[c]['envelope_only_mm'])<1e-6,'INSPECTION_DRIFT '+c)
            if result is None:
                rr=r.segments(a,allow_v6=c==READ);candidate=(lm[c]['envelope_only_mm']<=196+1e-8) if c!=READ else True
                result=r.render(rr,c,out/'repairs'/c,candidate);second=r.render(rr,c,out/'repeat'/c,candidate);req(result==second,'REPAIR_AUDIT_NONDETERMINISTIC '+c);f=out/'repairs'/c;q=out/'repeat'/c;req({p.name:s.sha(p) for p in f.iterdir()}=={p.name:s.sha(p) for p in q.iterdir()},'REPAIR_BYTES_NONDETERMINISTIC '+c);shutil.rmtree(q);result['repeat_byte_identical']=True
                if c==READ:sn='PASS_'+result['mode'].upper()
        results.append(dict(code=c,**result));
        if c==READ:PROGRESS['SNBPH4']=sn
        elif result['status']=='PASS':PROGRESS[result['mode']]+=1
        write_json(out/'quality_control'/f'case_{i:03d}.json',results[-1]);print('T10C_R1_CASE',i,'/200',c,result['status'],result['mode'],flush=True)
    write_json(out/'quality_control/case_audit.json',results);counts=Counter(z['mode'] for z in results if z['status']=='PASS' and z['code']!=READ);n=sum(z['status']=='PASS' for z in results);req(counts['preserved']==171 and same(snap),'FROZEN_DRIFT');req(s.sha(out/'private/key_DO_NOT_SHARE.csv')==s.sha(stage/'private/key_DO_NOT_SHARE.csv') and s.sha(out/'private/SELECTION_LOCK.json')==LOCK,'PRIVATE_COPY_DRIFT')
    status=f'T10C_R1_{"PASS" if n==200 else "FAIL"} PRESERVED=171 REPAIRED_SINGLE_PAGE={counts["single"]} REPAIRED_TALL={counts["tall"]} SNBPH4={sn} QC_PASS={n}/200 TEST_WAVEFORMS_READ=0 FROZEN_UNCHANGED=YES P7=DEFERRED'
    zp=None
    if n==200:
        zp=build_release(out,stage,selected,results);req(same(snap),'FROZEN_DRIFT_PRE_RELEASE')
    # All evidence stays outside public reader ZIP; no patient IDs in Director report.
    text=f'# T10C-R1 P5 repair and release report\n\n{status}\n\nSelection lock: {LOCK}\n\nOriginal staging manifest: {PIN}\n\nRepair inspection manifest: {INS}\n\n171 accepted ECG pairs preserved byte-identically. No model run or A4 test waveform read. Repairs use unchanged 25 mm/s, 10 mm/mV, 300 dpi and 8.2 pt lead labels. Compact mode uses local horizontal label footprint to choose vertical positions; otherwise one tall PNG and contiguous A4 print pages. All repaired images checked at full resolution against independent PDFium raster and exact PDF vectors; fresh rerender byte-identical. Preserved pairs revalidated against original receipts and PDFium at 100 dpi. No physical printer test. Poor signal quality not modified. SNBPH4 state: {sn}. A9 subset first 15 per group in locked order; group membership private. P7 deferred.\n\n| Code | Status | Mode | Print pages | Raster agreement |\n|---|---|---|---:|---:|\n'+''.join(f'| {z["code"]} | {z["status"]} | {z["mode"]} | {z.get("print_pages",0)} | {z.get("raster_match",0):.6f} |\n' for z in results)
    if n==200:text+='\nReader ZIP SHA-256: '+s.sha(zp)+'\n'
    manifest=''.join(f"{s.sha(p)}  {('reader_package.zip' if p==zp else p.relative_to(out).as_posix())}\n" for p in sorted(out.rglob('*')) if p.is_file() and p.name!='MANIFEST.sha256');s.write_once(out/'MANIFEST.sha256',manifest.encode());text+='\nOutput manifest SHA-256: '+s.sha(out/'MANIFEST.sha256')+'\n';s.write_once(rep,text.encode());
    req(same(snap),'FROZEN_DRIFT_FINAL');
    if zp is not None:
        final=out/'reader_package.zip';zp.rename(final)
        try:s.verify_manifest(out,s.blobsha(manifest.encode()))
        except BaseException:final.rename(zp);raise
    else:s.verify_manifest(out,s.blobsha(manifest.encode()))
    print('T10C_R1_MANIFEST_SHA256',s.sha(out/'MANIFEST.sha256'),flush=True);print(status,flush=True);return 0 if n==200 else 2

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',required=True);a=p.parse_args()
    try:sys.exit(run(Path(a.project_root).resolve()))
    except Exception as exc:
        traceback.print_exc();status=f"T10C_R1_FAIL PRESERVED={PROGRESS['preserved']} REPAIRED_SINGLE_PAGE={PROGRESS['single']} REPAIRED_TALL={PROGRESS['tall']} SNBPH4={PROGRESS['SNBPH4']} RELEASE_NOT_AUTHORIZED P7=DEFERRED";print(status,flush=True)
        if PROGRESS['preflight']:
            root=Path(a.project_root).resolve();rep=root/'reports/NCHU_5090_A03-T10C-R1_REPORT.md'
            if not rep.exists():s.write_once(rep,('# T10C-R1 blocked\n\n'+status+'\n\nReason: '+type(exc).__name__+'; inspect local log. No release authorized.\n').encode())
        sys.exit(2)
