"""T10D: packaging only, using public R1 artifacts. Python standard library."""
import argparse,csv,hashlib,io,json,os,re,shutil,stat,subprocess,sys,zipfile
from pathlib import Path,PurePosixPath
from t10d_form import form,paper,PURE

PIN_MANIFEST='e9819fc451d35bdd980b379e1d297290867c206979e6f5e96de749b91b355dac'
PIN_INSTRUCTIONS='6b163aff4d886feebe04c6e427ed8b6273234adf9d787eb8bfaff372435aaef7'
SHEET_COLS=['reading_order','code','reading','confidence','comment']
# Known study names, sampling terms, raw-ID patterns; no private mapping access.
FORBIDDEN=re.compile(r'\b(?:priority|group|batch|key|subset|record_id|batch_1|batch_2|category_v2|LSAS|SPH|Georgia|MIMIC(?:-IV)?|PTB(?:-XL)?|CPSC|PhysioNet|CinC(?:2021)?|Chapman|Shaoxing|Ningbo|G2|G3a|G3b|AF_only|AFL_only|SNOMED|dataset)\b|a-large-scale-12-lead|\b(?:(?:JS|HR)[0-9]{5,}|Q[0-9]{6,})\b|\b[0-9]{9,18}\b',re.I)
URL=re.compile(r'https?\s*:',re.I)

FORM_STATE='NOT_RUN'

class GateError(RuntimeError): pass

def req(ok,msg):
    if not ok:raise GateError(msg)

def safe(p,kind='file'):
    # Reject links and Windows junctions for every existing path component.
    for q in [p,*p.parents]:
        if q.exists() or q.is_symlink():
            st=q.lstat();req(not q.is_symlink() and not (getattr(st,'st_file_attributes',0)&getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',1024)),f'UNSAFE_ALIAS {q}')
    req(p.is_file() if kind=='file' else p.is_dir(),f'MISSING_{kind.upper()} {p}');return p

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def verify(p,expected):
    safe(p);req(digest(p)==expected,f'HASH_MISMATCH {p}');return expected

def parse_manifest(text):
    out={}
    for line in text.splitlines():
        m=re.fullmatch(r'([0-9a-fA-F]{64})  (.+)',line)
        req(m is not None,'MANIFEST_SYNTAX');h,n=m.groups();pp=PurePosixPath(n)
        req(not pp.is_absolute() and '\\' not in n and ':' not in n and all(x not in ('.','..') for x in n.split('/')) and pp.as_posix()==n and n.casefold() not in {z.casefold() for z in out},'MANIFEST_PATH_OR_DUPLICATE');out[n]=h.lower()
    req(bool(out),'MANIFEST_EMPTY');return out

def scan(text,where):
    m=FORBIDDEN.search(text);req(m is None,f'FORBIDDEN_TEXT {where} token={m.group(0) if m else ""}')

def sheet(p,n):
    with p.open(encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f);req(r.fieldnames==SHEET_COLS,f'SHEET_COLUMNS {p}');rows=list(r)
    req(len(rows)==n,f'SHEET_COUNT {p} expected={n} got={len(rows)}')
    out=[]
    for z in rows:
        req(set(z)==set(SHEET_COLS) and all(v is not None for v in z.values()),f'SHEET_ROW {p}')
        req(re.fullmatch(r'[A-Z0-9]{6}',z['code']) is not None,f'INVALID_BLIND_CODE {p}')
        req(re.fullmatch(r'[1-9][0-9]{0,2}',z['reading_order']) is not None,f'INVALID_READING_ORDER {p}')
        req(all(z[k]=='' for k in ['reading','confidence','comment']),f'SHEET_ALREADY_ANSWERED {p}')
        out.append((int(z['reading_order']),z['code']))
    return sorted(out)

def numbered(parts):
    flat=parts[0]+parts[1];req(len(parts[0])==75 and len(parts[1])==125,'PART_COUNTS');req(len({c for _,c in flat})==200,'DUPLICATE_CODE');req({i for i,_ in flat}==set(range(1,201)),'READING_ORDER_SET');req(all(p==sorted(p) for p in parts),'READING_ORDER_SORT')
    return [[dict(number=f'{j:03d}',code=c,original_reading_order=i) for j,(i,c) in enumerate(part,start)] for part,start in zip(parts,[1,76])]

def public_cases(rows):return [dict(number=z['number'],code=z['code']) for z in rows]

def preflight(root):
    safe(root,'dir');base=root/'outputs/T10C_R1';mp=base/'MANIFEST.sha256';instr=root/'documents/reader_instructions/ECG_reader_instructions_VI_EN.html'
    verify(mp,PIN_MANIFEST);verify(instr,PIN_INSTRUCTIONS);print('T10D_PIN_PASS MANIFEST='+PIN_MANIFEST+' INSTRUCTIONS='+PIN_INSTRUCTIONS,flush=True)
    entries=parse_manifest(mp.read_text(encoding='utf-8-sig'));rp=safe(base/'reader_package','dir');safe(rp/'print','dir')
    snap={mp:PIN_MANIFEST,instr:PIN_INSTRUCTIONS}
    def public_verify(p):
        rel=p.relative_to(base).as_posix();req(rel.startswith('reader_package/') and rel in entries,f'MISSING_PUBLIC_MANIFEST_ENTRY {rel}');snap[p]=verify(p,entries[rel]);return p
    p1=public_verify(rp/'reader_sheet_part1.csv');p2=public_verify(rp/'reader_sheet_part2.csv');parts=numbered([sheet(p1,75),sheet(p2,125)]);codes={z['code'] for p in parts for z in p}
    expected={c+'.png' for c in codes};expected_pdf={c+'.pdf' for c in codes}
    req({p.name for p in rp.glob('*.png')}==expected,'PUBLIC_PNG_SET_MISMATCH');req({p.name for p in (rp/'print').glob('*.pdf')}==expected_pdf,'PUBLIC_PDF_SET_MISMATCH')
    for c in sorted(codes):public_verify(rp/(c+'.png'));public_verify(rp/'print'/(c+'.pdf'))
    text=instr.read_text(encoding='utf-8-sig');scan(text,'START_HERE.html');req(not URL.search(text),'EXTERNAL_URL START_HERE.html');print('T10D_PREFLIGHT_PASS SET1=75 SET2=125 PNG=200 PDF=200 PRIVATE_READ=0',flush=True)
    return rp,instr,parts,snap

def form_validate(text,cases):
    m=re.search(r'^const cases=(\[.*\]);$',text,re.M);req(m is not None and json.loads(m.group(1))==cases,'FORM_EMBEDDED_CASES')
    req(not URL.search(text),'FORM_EXTERNAL_URL');req("'images/'+c.number+'_'+c.code+'.png'" in text and "'print/'+c.number+'_'+c.code+'.pdf'" in text,'FORM_PATH_PATTERN');req(PURE in text,'FORM_LOGIC_SOURCE')

def folder_files(p):return {x.relative_to(p).as_posix() for x in p.rglob('*') if x.is_file()}

def verify_set(folder,setname,rows,rp,snap):
    cases=public_cases(rows);expected={'START_HERE.html','Reading_Form.html','Answer_Sheet.html'}
    for c in cases:
        stem=c['number']+'_'+c['code']
        for sub,ext,original in [('images','.png',rp/(c['code']+'.png')),('print','.pdf',rp/'print'/(c['code']+'.pdf'))]:
            name=sub+'/'+stem+ext;expected.add(name);verify(folder/name,snap[original])
    req(folder_files(folder)==expected,'SET_FILE_ALLOWLIST '+setname)
    for name in expected:
        scan(name,name)
        if name.endswith('.html'):
            txt=(folder/name).read_text(encoding='utf-8-sig');scan(txt,name);req(not URL.search(txt),'EXTERNAL_URL '+name)
    form_validate((folder/'Reading_Form.html').read_text(encoding='utf-8'),cases)
    actual=re.findall(r'<tr><td>(\d{3})</td><td>([A-Z0-9]{6})</td>',(folder/'Answer_Sheet.html').read_text(encoding='utf-8'));req(actual==[(c['number'],c['code']) for c in cases],'PAPER_CASE_LIST')
    return expected

def zip_set(folder,zp,expected):
    prefix=folder.name+'/'
    with zipfile.ZipFile(zp,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as zz:
        for name in sorted(expected):
            info=zipfile.ZipInfo(prefix+name,date_time=(2026,11,30,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
            with (folder/name).open('rb') as fi,zz.open(info,'w') as fo:shutil.copyfileobj(fi,fo,1024*1024)
    with zipfile.ZipFile(zp) as zz:
        req(len(zz.namelist())==len(expected) and set(zz.namelist())=={prefix+n for n in expected},'ZIP_FILE_SET');req(zz.testzip() is None,'ZIP_CRC')
        for n in sorted(expected):
            arc=prefix+n;scan(arc,arc)
            with zz.open(arc) as f:h=hashlib.file_digest(f,'sha256').hexdigest()
            req(h==digest(folder/n),'ZIP_FILE_HASH '+arc)
            if n.endswith('.html'):scan(zz.read(arc).decode('utf-8-sig'),arc)
    return digest(zp)

NODE_TESTS=r'''
const assert=require('node:assert/strict');const t='2026-11-30T12:00:00.000Z';const c=cases[0];let a=blank();assert.equal(done(a),false);a=choose(a,'AF',t);assert.equal(done(a),false);a=confidence(a,'3',t);assert.equal(done(a),true);a=choose(a,'UNCERTAIN',t);assert.equal(a.confidence,'1');assert.throws(()=>confidence(a,'2',t));a=choose(a,'OTHER',t);assert.equal(a.confidence,'');a=editComment(a,'Ghi chú, "test"',t);a=tick(a,true,t);assert.equal(a.reading,'UNCERTAIN');assert.equal(a.confidence,'1');assert.equal(a.comment,'Ghi chú, "test"; AF+AFL');a=tick(a,false,t);assert.equal(a.comment,'Ghi chú, "test"');assert.equal(a.reading,'UNCERTAIN');a=tick(a,true,t);a=choose(a,'AFL',t);assert.equal(a.both,false);assert.equal(a.comment,'Ghi chú, "test"');assert.equal(a.confidence,'');a=confidence(a,'2',t);assert.equal(done(a),true);
const person={initials:'=X',specialty:'@Cardio, "VN"',years:'12'};const ans={[c.code]:a};const encoded=exportCSV(setName,cases,ans,person);assert.equal(encoded.charCodeAt(0),0xFEFF);assert.ok(encoded.includes("'=X"));assert.ok(encoded.includes("'@Cardio"));const decoded=importCSV(encoded,setName,cases);assert.deepEqual(decoded.reader,person);assert.deepEqual(decoded.answers[c.code],a);assert.equal(exportCSV(setName,cases,decoded.answers,decoded.reader),encoded);assert.equal(firstUnanswered(cases,decoded.answers),1);assert.throws(()=>importCSV(encoded,setName==='Set1'?'Set2':'Set1',cases));assert.throws(()=>importCSV(encoded.replace('"'+c.code+'"','"ZZZZZZZ"'),setName,cases));assert.throws(()=>importCSV(encoded.replace('"'+c.number+'"','"999"'),setName,cases));assert.throws(()=>importCSV(encoded.replace('"AFL"','"BAD"'),setName,cases));assert.throws(()=>parseCSV('"unclosed'));for(const v of ['=1','+abc','-1','@abc',"'=x","''a",'a,b','"abc"','Việt'])assert.equal(restore(protect(v)),v);console.log('T10D_FORM_LOGIC_PASS '+setName);
'''

def node_check(folder,setname,cases,node):
    txt=(folder/'Reading_Form.html').read_text(encoding='utf-8');js=txt.split('<script>\n',1)[1].split('\n// Browser controls\n',1)[0];req(PURE in js,'NODE_EXTRACT')
    result=subprocess.run([node,'-'],input=(js+'\n'+NODE_TESTS).encode('utf-8'),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60,check=False);print(result.stdout.decode('utf-8',errors='replace'),end='',flush=True);req(result.returncode==0,'FORM_LOGIC_FAILED '+setname)

def make_manifest(p):
    files=sorted(folder_files(p));req('MANIFEST.sha256' not in files,'MANIFEST_ALREADY_EXISTS');text=''.join(f'{digest(p/n)}  {n}\n' for n in files);(p/'MANIFEST.sha256').write_bytes(text.encode());return digest(p/'MANIFEST.sha256')

def build(root,doctor,rep):
    global FORM_STATE
    FORM_STATE='NOT_RUN'
    rp,instr,parts,snap=preflight(root)
    # Create only after input checks; publish after verifying the entire work directory.
    doctor.mkdir(exist_ok=True);safe(doctor,'dir');req(not any(doctor.iterdir()),'DOCTOR_NOT_EMPTY');work=doctor/'.t10d_work';work.mkdir();node=shutil.which('node');logic='NOT_RUN';published=[];info=[]
    try:
        for i,rows in enumerate(parts,1):
            setname=f'Set{i}';folder=work/f'ECG_{setname}';folder.mkdir();(folder/'images').mkdir();(folder/'print').mkdir();shutil.copyfile(instr,folder/'START_HERE.html');verify(folder/'START_HERE.html',snap[instr]);cases=public_cases(rows)
            (folder/'Reading_Form.html').write_bytes(form(setname,cases).encode('utf-8'));(folder/'Answer_Sheet.html').write_bytes(paper(setname,cases).encode('utf-8'))
            for c in cases:
                stem=c['number']+'_'+c['code'];shutil.copyfile(rp/(c['code']+'.png'),folder/'images'/(stem+'.png'));shutil.copyfile(rp/'print'/(c['code']+'.pdf'),folder/'print'/(stem+'.pdf'))
            expected=verify_set(folder,setname,rows,rp,snap)
            if node:
                FORM_STATE='FAIL';node_check(folder,setname,cases,node)
                if i==2:FORM_STATE='PASS'
            zp=work/(folder.name+'.zip');h=zip_set(folder,zp,expected);info.append((zp.name,len(rows),zp.stat().st_size,h));print(f'T10D_SET_PASS {setname} CASES={len(rows)} ZIP_FILES={len(expected)} SHA256={h}',flush=True)
        logic='PASS' if node else 'NOT_RUN'
        if not node:print('FORM_LOGIC_NOT_RUN NODE_NOT_FOUND',flush=True)
        internal=work/'_FOR_TUAN_DO_NOT_SEND';internal.mkdir();with_map=internal/'number_code_map.csv'
        with with_map.open('w',encoding='utf-8',newline='') as f:
            w=csv.writer(f,lineterminator='\n');w.writerow(['set','number','code','original_reading_order']);w.writerows((f'Set{i}',z['number'],z['code'],z['original_reading_order']) for i,p in enumerate(parts,1) for z in p)
        for p,h in snap.items():verify(p,h)
        mh=make_manifest(work);manifest=parse_manifest((work/'MANIFEST.sha256').read_text());req(len(manifest)==409,'DOCTOR_MANIFEST_COUNT');req(set(manifest)==folder_files(work)-{'MANIFEST.sha256'},'DOCTOR_MANIFEST_FILE_SET');print('T10D_INPUTS_UNCHANGED PASS',flush=True)
        status=f'T10D_PASS SET1=75 SET2=125 FORM_LOGIC={logic}'
        report=['# NCHU_5090_A03-T10D Report','','Date: 2026-11-30. Amendment A9.1. Packaging only.','',f'R1 manifest SHA-256: `{PIN_MANIFEST}`.',f'Instructions SHA-256: `{PIN_INSTRUCTIONS}`.','', '| File | ECG count | Bytes | SHA-256 |','|---|---:|---:|---|']+[f'| {n} | {cnt} | {size} | `{h}` |' for n,cnt,size,h in info]+['',f'Doctor/MANIFEST.sha256 SHA-256: `{mh}`.','', 'Tests: pinned inputs PASS; 400 byte-identical media copies PASS; 2 byte-identical instruction copies PASS; numbering 001–200 and disjoint original orders PASS; embedded lists and file references PASS; paper rows PASS; text/name scan and external URL check PASS; ZIP CRC, contents and file hashes PASS; private mapping outside ZIP PASS; public input hashes unchanged PASS.',f'Form pure logic: {logic}.','', 'Limitations: no real browser file://, browser storage or printing test in this execution. No raw waveforms, private R1 files, model, rendering, or installations. Text scan uses known forbidden words and recognizable ID patterns; no private identifier lookup was performed. Media contents inherit R1 QC and are byte-identical. CSV import preserves partial answers; completion requires both reading and confidence. Formula-like text is apostrophe-escaped, including literal leading apostrophes for reversible import. Browser download initiation cannot verify a file was saved.','', 'Manual check (Chrome and Edge, before distributing): open START_HERE and Reading_Form from extracted folder; inspect first and last numbers and a tall ECG; toggle actual pixels and open print PDF; choose UNCERTAIN and verify confidence 1 only; toggle both and verify AF+AFL tag; change back to AF and verify confidence cleared; leave a partial answer and reopen to verify autosave or visible red warning; download CSV, import it, reject other set; preview paper sheet A4. Use a disposable extraction for tests, then send untouched ZIPs.','',status]
        # No reader ZIP is published until all checks are complete.
        for p in sorted(work.iterdir()):
            dst=doctor/p.name;req(not dst.exists(),'PUBLISH_COLLISION');p.rename(dst);published.append(dst)
        work.rmdir()
        for n,h in manifest.items():verify(doctor/n,h)
        verify(doctor/'MANIFEST.sha256',mh)
        with rep.open('x',encoding='utf-8',newline='\n') as f:f.write('\n'.join(report)+'\n')
        print('T10D_MANIFEST_SHA256 '+mh,flush=True);print(status,flush=True)
    except Exception:
        # Roll back only files created by this invocation; never touch pre-existing contents.
        for p in reversed(published):
            if p.is_dir():shutil.rmtree(p)
            else:p.unlink()
        if work.exists():shutil.rmtree(work)
        raise

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--project-root',required=True);a=ap.parse_args();root=Path(a.project_root).absolute();doctor=root/'Doctor';rep=root/'reports/NCHU_5090_A03-T10D_REPORT.md'
    try:
        req(root.name=='NCHU_5090_A03','PROJECT_MISMATCH');safe(root/'reports','dir');req(not rep.exists() and not rep.is_symlink(),'REPORT_EXISTS_STOP')
        if doctor.exists() or doctor.is_symlink():safe(doctor,'dir');req(not any(doctor.iterdir()),'DOCTOR_NOT_EMPTY')
        build(root,doctor,rep);return 0
    except Exception as e:
        msg=f'T10D_FAIL SET1=75 SET2=125 FORM_LOGIC={FORM_STATE}'
        print(f'T10D_ERROR {type(e).__name__}: {e}',flush=True);print(msg,flush=True)
        if not rep.exists() and not rep.is_symlink() and (root/'reports').is_dir():
            try:
                with rep.open('x',encoding='utf-8') as f:f.write(f'# T10D failure report\n\n{type(e).__name__}: {e}\n\nNo reader package authorized. Counts are targets, not validated output.\n\n{msg}\n')
            except OSError:pass
        return 1
if __name__=='__main__':sys.exit(main())
