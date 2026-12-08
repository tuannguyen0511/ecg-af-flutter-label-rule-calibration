"""T10C0: audit-only LSAS ECG printing preview. No models or test waveforms."""
import argparse
import csv
import hashlib
import re
import sys
import tempfile
import traceback
from collections import Counter
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import matplotlib
matplotlib.use('Agg')
matplotlib.rcdefaults()
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

PIN = '0df8f107f572e215fc89e52f49865166d1009deb1ba223c19e80bb92ebe87edb'
PREFIX = 'a-large-scale-12-lead-electrocardiogram-database-for-arrhythmia-study-1.0.0/WFDBRecords/'
RID = re.compile(re.escape(PREFIX)+r'(\d{2})/(\d{3})/JS\d+\Z')
LEADS = ('I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6')
LAYOUT = (('I','aVR','V1','V4'),('II','aVL','V2','V5'),('III','aVF','V3','V6'),('II',),('V1',))
PAGE = (297.,210.)
BASELINES = (180.,143.,106.,69.,32.)
X = 25.
DPI = 300
FOOTER = 'PREVIEW {} | 25 mm/s | 10 mm/mV | 500 Hz | unfiltered'

class RejectedRecord(Exception):
    pass

def req(v, message):
    if not v:
        raise RuntimeError('T10C0_'+message)

def log(*a):
    print(*a, flush=True)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def safe(base,rel):
    p=base/rel
    req(not Path(rel).is_absolute() and '..' not in Path(rel).parts and p.resolve()==p.absolute() and p.is_relative_to(base),'UNSAFE_PATH '+str(rel))
    return p

def frozen(root):
    folder=root/'outputs/T04';p=folder/'MANIFEST.sha256';req(sha(p)==PIN,'T04_MANIFEST_PIN')
    snap={p:PIN}; names=set()
    for line in p.read_text(encoding='utf-8-sig').splitlines():
        m=re.fullmatch(r'([0-9a-fA-F]{64})\s+\*?(.+)',line);req(m,'MANIFEST_FORMAT')
        rel=m[2].replace('\\','/');req(rel not in names,'MANIFEST_DUPLICATE');names.add(rel)
        q=safe(folder,rel);h=m[1].lower();req(q.is_file() and sha(q)==h,'FROZEN_MEMBER '+rel);snap[q]=h
    req({'scores_lsas_audit.csv','a4_split_manifest.csv'}<=names,'REQUIRED_MANIFEST_MEMBERS')
    log('T10C0_T04_MANIFEST_PASS',PIN,'files='+str(len(names)))
    return snap

def rows(p,required):
    with p.open(encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f);cols=r.fieldnames or [];req(set(required)<=set(cols),'COLUMN_MISSING '+str(p)+' actual='+str(cols));rr=list(r)
    req(rr and all(None not in z and all(z[k] is not None for k in required) for z in rr),'CSV_MALFORMED '+str(p));log('T10C0_INPUT',p,len(rr),cols);return rr

def unique(rr):
    d={r['record_id']:r for r in rr};req(len(d)==len(rr) and '' not in d,'DUPLICATE_OR_EMPTY_ID');return d

def batch(s):
    req(re.fullmatch(r'\d{1,2}',s.strip()) is not None,'BATCH_FORMAT '+repr(s));return int(s)

def candidates(audit,split):
    aa=unique(audit);ss=unique(split);result=[]
    test={k for k,r in ss.items() if r['split_a4']=='test'}
    for rid,r in aa.items():
        if r['category_v2']!='neither' or batch(r['batch_1'])<22:continue
        req(rid in ss,'AUDIT_ID_MISSING_FROM_A4 '+rid);m=ss[rid]
        req(rid not in test and m['split_a4'] not in ('calibration','test') and m['set_type']!='a4_primary','NON_AUDIT_ID '+rid)
        b=batch(r['batch_1']);match=RID.fullmatch(rid)
        req(match and int(match[1])==b and batch(m['batch_1'])==b and m['category_v2']=='neither','METADATA_OR_PATH_DRIFT '+rid)
        # Disjoint from all T10C groups: AF/AFL groups are excluded by category;
        # neither group is calibration batch 01..10.
        result.append(rid)
    return sorted(result)

def read_candidate(raw,rid,wfdb):
    p=safe(raw,rid)
    for ext in ('.hea','.mat'):
        q=p.with_suffix(ext)
        req(q.is_file() and q.resolve()==q.absolute(),'RAW_FILE_MISSING_OR_ALIAS '+str(q))
    # Inspect only the authorized audit header, not a test header.
    text=p.with_suffix('.hea').read_text(encoding='utf-8-sig')
    dx=[line.partition(':')[2] for line in text.splitlines() if re.match(r'^\s*#\s*Dx\s*:',line,re.I)]
    if not dx:raise RejectedRecord('DX_MISSING')
    codes={token.strip() for line in dx for token in line.split(',')}
    if '426783006' not in codes:raise RejectedRecord('DX_NOT_MATCHED')
    try:
        h=wfdb.rdheader(str(p))
    except Exception as e:raise RejectedRecord('HEADER_UNREADABLE '+type(e).__name__) from e
    req(h.file_name and all(z==p.name+'.mat' for z in h.file_name),'HEADER_FILE_SCOPE '+rid)
    if h.fs!=500 or h.n_sig!=12 or h.sig_len!=5000:raise RejectedRecord('HEADER_GEOMETRY')
    try:r=wfdb.rdrecord(str(p),physical=True)
    except Exception as e:raise RejectedRecord('WAVEFORM_UNREADABLE '+type(e).__name__) from e
    a=np.asarray(r.p_signal,dtype=np.float64)
    if a.shape!=(5000,12) or not np.isfinite(a).all():raise RejectedRecord('SHAPE_OR_NONFINITE')
    names=[str(n).strip().upper() for n in r.sig_name];expected=[n.upper() for n in LEADS]
    req(len(names)==12 and set(names)==set(expected),'LEAD_ORDER '+rid)
    idx=[names.index(n) for n in expected];f={'mv':1.,'uv':.001,'v':1000.}
    units=[str(r.units[j]).strip().lower().replace('μ','u').replace('µ','u') for j in idx]
    req(all(u in f for u in units),'UNSUPPORTED_UNIT '+rid)
    a=a[:,idx]*np.array([f[u] for u in units]);req(np.isfinite(a).all(),'UNIT_CONVERSION_NONFINITE')
    return a

def select(raw,ids,wfdb):
    selected=[];reasons=Counter()
    for rid in ids:
        try:a=read_candidate(raw,rid,wfdb)
        except RejectedRecord as e:reasons[str(e)]+=1;continue
        selected.append((rid,a))
        if len(selected)==5:break
    req(len(selected)==5,'FEWER_THAN_FIVE_READABLE '+str(dict(reasons)))
    return selected,reasons

def figure(a,n):
    req(a.shape==(5000,12) and np.isfinite(a).all(),'DISPLAY_SHAPE')
    a=a-np.median(a,axis=0,keepdims=True)
    # Full-page coordinate system: 1 data unit = 1 mm on physical page.
    fig=plt.figure(figsize=(PAGE[0]/25.4,PAGE[1]/25.4),dpi=DPI,facecolor='white')
    ax=fig.add_axes([0,0,1,1],frameon=False);ax.set_xlim(0,PAGE[0]);ax.set_ylim(0,PAGE[1]);ax.set_axis_off();ax.set_autoscale_on(False)
    for step,col,lw in ((1,'#f3c8c8',.23),(5,'#e49b9b',.42)):
        seg=[[(x,10),(x,200)] for x in range(10,286,step)]+[[(10,y),(285,y)] for y in range(10,201,step)]
        ax.add_collection(LineCollection(seg,colors=col,linewidths=lw,zorder=0))
    warnings=[];names=[]
    for i,(leads,y) in enumerate(zip(LAYOUT,BASELINES)):
        # 200 ms (5 mm) wide and 1 mV (10 mm) high. Pulse starts before signal.
        ax.plot([12,14,14,19,19,23],[y,y,y+10,y+10,y,y],color='#181818',lw=.65,zorder=2)
        rowmin,rowmax=y,y+10
        for j,lead in enumerate(leads):
            lo=j*1250 if i<3 else 0;hi=lo+1250 if i<3 else 5000
            x=X+25*(lo+np.arange(hi-lo))/500.;v=y+10*a[lo:hi,LEADS.index(lead)]
            line,=ax.plot(x,v,color='#171717',lw=.65,zorder=3,solid_capstyle='round',clip_on=True)
            line.get_path().should_simplify=False
            labelx=X+25*lo/500.+1;labely=y+13
            ax.text(labelx,labely,lead,fontsize=8.2,weight='medium',ha='left',va='bottom',color='#222222',zorder=4)
            names.append(lead);rowmin=min(rowmin,float(v.min()));rowmax=max(rowmax,float(v.max()))
        # Conservative band crossing flag; does not suppress or rescale the trace.
        upper=200 if i==0 else (BASELINES[i-1]+y)/2
        lower=10 if i==4 else (BASELINES[i+1]+y)/2
        if rowmax>upper or rowmin<lower:warnings.append(f'row {i+1}: row-band crossing (min={rowmin:.3f} mm, max={rowmax:.3f} mm, band={lower:.1f}..{upper:.1f} mm)')
        if rowmax>210 or rowmin<0:warnings.append(f'row {i+1}: trace exceeds physical page')
    for j in (1,2,3):
        x=X+62.5*j
        # unobtrusive column divider markers, no fabricated samples between segments
        for y in BASELINES[:3]:ax.plot([x,x],[y-2,y+2],lw=.4,color='#777777',zorder=1)
    ax.text(PAGE[0]/2,5,FOOTER.format(n),ha='center',va='center',fontsize=8,color='#333333')
    fig.canvas.draw()
    p=ax.transData.transform([[0,0],[25,0],[0,10]])*25.4/fig.dpi
    d1=float(p[1,0]-p[0,0]);d2=float(p[2,1]-p[0,1]);req(abs(d1-25)<1e-8 and abs(d2-10)<1e-8,'SCALE_TEST')
    req(np.allclose(fig.get_size_inches()*25.4,PAGE,atol=1e-8),'PAGE_DIMENSIONS')
    actual=[t.get_text() for t in ax.texts];req(actual==names+[FOOTER.format(n)] and len(fig.texts)==0,'UNEXPECTED_TEXT')
    return fig,warnings,(d1,d2)

def render(selected,out):
    warnings={};pdf=out/'preview.pdf';req(not pdf.exists(),'PDF_EXISTS')
    with PdfPages(pdf,metadata={'Title':'ECG rendering preview','Author':'','Subject':'','Keywords':'','Creator':'T10C0','CreationDate':None,'ModDate':None}) as doc:
        for n,(_,a) in enumerate(selected,1):
            fig,issues,scale=figure(a,n);name=f'preview_{n:02d}.png';p=out/name
            try:
                # no tight_layout or bbox_inches='tight'; explicit rc context also defeats user defaults.
                with matplotlib.rc_context({'savefig.bbox':None,'savefig.pad_inches':0,'pdf.fonttype':3,'pdf.use14corefonts':True,'path.simplify':False}):
                    fig.savefig(p,dpi=DPI,bbox_inches=None,pad_inches=0,metadata={'Software':'T10C0'})
                    doc.savefig(fig,bbox_inches=None,pad_inches=0)
                with Image.open(p) as im:
                    expected=np.array(PAGE)*DPI/25.4
                    req(np.max(np.abs(np.array(im.size)-expected))<=1,'PNG_PIXEL_SCALE')
                    req(all(abs(x-DPI)<.1 for x in im.info.get('dpi',(0,0))),'PNG_DPI')
                    req(set(im.info)<= {'Software','dpi'},'PNG_METADATA '+str(list(im.info)))
                warnings[name]=issues;log('T10C0_RENDER_PASS',name,'SCALE_MM='+str(scale),'FLAGS='+str(len(issues)))
            finally:plt.close(fig)
    # Matplotlib emits uncompressed Page dictionaries; validate physical page size in points.
    b=pdf.read_bytes();boxes=re.findall(rb'/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]',b)
    count=len(re.findall(rb'/Type\s*/Page\b',b));req(count==len(selected) and len(boxes)==count,'PDF_PAGE_COUNT_OR_BOX')
    req(all(np.allclose(np.array([float(x),float(y)])*25.4/72,PAGE,atol=1e-6) for x,y in boxes),'PDF_PHYSICAL_SIZE')
    log('T10C0_PDF_PASS',count,'A4_LANDSCAPE_MM=297x210');return warnings

def selftest():
    from types import SimpleNamespace
    def must_fail(fn):
        try:fn()
        except RuntimeError:return
        raise AssertionError('expected failure')
    rid=PREFIX+'22/220/JS00123';r=dict(record_id=rid,batch_1='22',category_v2='neither');m=dict(r,split_a4='audit',set_type='audit')
    assert candidates([r],[m])==[rid]
    must_fail(lambda:candidates([r],[dict(m,split_a4='test')]))
    must_fail(lambda:candidates([r],[dict(m,batch_1='23')]))
    assert candidates([dict(r,category_v2='AF_only')],[m])==[]
    assert candidates([dict(r,batch_1='21')],[m])==[]
    t=np.arange(5000)/500.;a=np.tile((.18*np.sin(2*np.pi*1.2*t)+.08*np.sin(2*np.pi*6*t))[:,None],(1,12))
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp).resolve();p=base/rid;p.parent.mkdir(parents=True);p.with_suffix('.hea').write_text('#Dx: 426783006, 123\n');p.with_suffix('.mat').touch()
        mock=SimpleNamespace(rdheader=lambda p:SimpleNamespace(file_name=['JS00123.mat']*12,fs=500,n_sig=12,sig_len=5000),rdrecord=lambda p,physical:SimpleNamespace(p_signal=a[:,::-1]*1000,sig_name=LEADS[::-1],units=['uV']*12))
        assert np.allclose(read_candidate(base,rid,mock),a)
        p.with_suffix('.hea').write_text('#Dx: 1426783006\n')
        try:read_candidate(base,rid,mock);raise AssertionError('exact Dx token required')
        except RejectedRecord:pass
        p.with_suffix('.hea').write_text('#Dx: 426783006\n');mock.rdheader=lambda p:SimpleNamespace(file_name=['../escape.mat']*12,fs=500,n_sig=12,sig_len=5000)
        must_fail(lambda:read_candidate(base,rid,mock))
    f,w,s=figure(a,1);assert not w and np.allclose(s,(25,10));plt.close(f)
    a2=a.copy();a2[50,0]=25;f,w,s=figure(a2,2);assert any('physical page' in v for v in w);plt.close(f)
    with tempfile.TemporaryDirectory() as tmp:render([('SYNTHETIC',a)]*5,Path(tmp))
    log('T10C0_SELFTEST_PASS selection_scope=YES exact_Dx=YES units=YES header_scope=YES scale=YES overflow=YES png_pdf=YES')

def run(root):
    import wfdb
    req(root.name=='NCHU_5090_A03','PROJECT_ROOT');out=root/'outputs/T10C0';report=root/'reports/NCHU_5090_A03-T10C0_REPORT.md'
    req(not out.exists() and not report.exists(),'OUTPUT_EXISTS_STOP');req(out.parent.is_dir() and report.parent.is_dir() and out.parent.resolve()==out.parent.absolute() and report.parent.resolve()==report.parent.absolute(),'OUTPUT_PARENT_MISSING_OR_ALIAS')
    snap=frozen(root);folder=root/'outputs/T04';raw=(root.parent/'Shared_Data/raw/LSAS-ECG_ecg-arrhythmia_v1.0.0');req(raw.is_dir() and raw.resolve()==raw.absolute(),'RAW_ROOT_MISSING_OR_ALIAS '+str(raw));log('T10C0_RAW_ROOT',raw)
    aa=rows(folder/'scores_lsas_audit.csv',('record_id','batch_1','category_v2'));ss=rows(folder/'a4_split_manifest.csv',('record_id','batch_1','category_v2','set_type','split_a4'))
    req(sum(r['split_a4']=='test' for r in ss)==4895,'A4_TEST_COUNT');ids=candidates(aa,ss);req(len(ids)>=5,'CANDIDATE_COUNT');log('T10C0_CANDIDATES',len(ids),'A4_TEST_WAVEFORMS_READ=0 P5_GROUP_OVERLAP=0')
    selected,reasons=select(raw,ids,wfdb);log('T10C0_SELECTION_PASS',len(selected),'SKIPPED',dict(reasons))
    out.mkdir(exist_ok=False);warnings=render(selected,out)
    req(all(sha(p)==h for p,h in snap.items()),'FROZEN_DRIFT');files=sorted(out.iterdir());req({p.name for p in files}=={'preview.pdf',*(f'preview_{n:02d}.png' for n in range(1,6))},'OUTPUT_SET')
    p=out/'MANIFEST.sha256';p.write_text(''.join(f'{sha(q)}  {q.name}\n' for q in files),encoding='ascii',newline='\n');mh=sha(p)
    lines=['# T10C0 ECG rendering preview','',f'UTC: {datetime.now(timezone.utc).isoformat()}','',f'T04 manifest SHA-256: {PIN}',f'Output manifest SHA-256: {mh}',f'Audit candidates before Dx/readability checks: {len(ids)}',f'Ordered selected ID list SHA-256 (IDs not disclosed): {hashlib.sha256(chr(10).join(rid for rid,_ in selected).encode()).hexdigest()}',f'Skipped while selecting first five: {dict(reasons)}','A4 test waveform access: NO. P5 sampling eligibility overlap: 0 (different category/batch/split).','Selected records: 5. No model inference. Frozen T04 verified before and after.','', '## Rendering','A4 landscape 297 x 210 mm; 300 dpi PNG; five-page PDF; actual size / 100% print (disable fit-to-page).','Grid: 1 mm / 5 mm. Paper speed: 25 mm/s. Gain: 10 mm/mV. Calibration pulse: 1 mV, 200 ms.','3 x 4 sequential 2.5 s segments; full 10 s II and V1 rhythm strips. Per-lead median subtraction only; no filtering.','Scale verified from figure coordinate transform: 1 s = 25 mm; 1 mV = 10 mm. PDF MediaBox verified.','Image text restricted to lead names and prescribed footer; no identifiers or diagnosis.','', '## Overflow and row-band flags','A row-band flag is conservative: a trace exceeds the midpoint between rows or grid boundary. No rescaling applied.']
    for name,issues in warnings.items():lines.append(f'- {name}: '+('; '.join(issues) if issues else 'none'))
    lines+=['','T10C0_PASS']
    with report.open('x',encoding='utf-8',newline='\n') as f:f.write('\n'.join(lines)+'\n')
    log('T10C0_MANIFEST_SHA256',mh);log('T10C0_PASS PREVIEWS=5 PDF_PAGES=5 A4_TEST_WAVEFORMS_READ=0 P5_GROUP_OVERLAP=0 FROZEN_UNCHANGED=YES FLAGGED_IMAGES='+str(sum(bool(w) for w in warnings.values())))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root');p.add_argument('--self-test',action='store_true');args=p.parse_args()
    try:
        if args.self_test:selftest()
        else:req(args.project_root,'PROJECT_ROOT_REQUIRED');run(Path(args.project_root).resolve())
    except Exception:
        traceback.print_exc();log('T10C0_FAIL PARTIAL_OUTPUT_PRESERVED=YES');sys.exit(2)
