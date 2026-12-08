"""HF2 preview-only renderer. No test waveform access, no gain changes.
Preserve HF1 outputs and require identical ordered record-ID digest.
"""
import argparse, csv, hashlib, json, re, sys, tempfile, traceback
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
import t10c0_preview as old

PAGE=old.PAGE; DPI=old.DPI; LAYOUT=old.LAYOUT; LEADS=old.LEADS
PIN_OLD='5f2cdb6cc045e18096821f878b1a8bc4a833d5f06bab1b412d2bcf6092da558e'
PIN_SOURCE='2ab5ceb1376c26a8b839a53c2d68b9b415edf20286b26890eb272919720c4925'
LOW,HIGH=10.,200.
STROKE_PAD=.35; LABEL_GAP=1.; LABEL_BAND=3.5; ROW_GAP=1.5
class LayoutBlocked(RuntimeError):pass

def req(ok,msg):
    if not ok: raise RuntimeError('T10C0_HF2_'+msg)
def log(*x): print(*x,flush=True)
def digest_ids(selected): return hashlib.sha256('\n'.join(r for r,_ in selected).encode()).hexdigest()
def old_receipts(root):
    folder=root/'outputs/T10C0'; m=folder/'MANIFEST.sha256'; r=root/'reports/NCHU_5090_A03-T10C0_REPORT.md'; s=root/'src/t10c0_preview.py'
    for p in (folder,m,r,s):req(p.exists() and p.resolve()==p.absolute(),'UNSAFE_OLD_PATH '+str(p))
    req(old.sha(m)==PIN_OLD,'OLD_MANIFEST_PIN');req(old.sha(s)==PIN_SOURCE,'OLD_SOURCE_PIN')
    snap={m:PIN_OLD,r:old.sha(r),s:PIN_SOURCE}; names=set()
    for line in m.read_text(encoding='utf-8-sig').splitlines():
        z=re.fullmatch(r'([0-9a-f]{64})\s+\*?(.+)',line);req(z is not None,'OLD_MANIFEST_FORMAT');name=z[2];req(name not in names,'OLD_MANIFEST_DUPLICATE');names.add(name);p=old.safe(folder,name);req(p.is_file() and old.sha(p)==z[1],'OLD_MEMBER_DRIFT '+name);snap[p]=z[1]
    req(names=={'preview.pdf',*(f'preview_{i:02d}.png' for i in range(1,6))},'OLD_MEMBER_SET')
    text=r.read_text(encoding='utf-8-sig');d=re.findall(r'^Ordered selected ID list SHA-256 \(IDs not disclosed\): ([0-9a-f]{64})$',text,re.M)
    req(len(d)==1 and f'Output manifest SHA-256: {PIN_OLD}' in text and 'T10C0_PASS' in text,'OLD_REPORT_RECEIPT');log('T10C0_HF2_OLD_PREVIEW_PASS',PIN_OLD,'FILES=6');return snap,d[0]

def segments(a):
    req(a.shape==(5000,12) and np.isfinite(a).all(),'DISPLAY_SHAPE');a=a-np.median(a,axis=0,keepdims=True)
    rr=[]
    for i,leads in enumerate(LAYOUT):
        r=[]
        for j,lead in enumerate(leads):
            lo=j*1250 if i<3 else 0;hi=lo+(1250 if i<3 else 5000)
            r.append((lead,25.+np.arange(lo,hi)/20.,10.*a[lo:hi,LEADS.index(lead)]))
        rr.append(r)
    return rr

def plan(extents):
    # A dedicated label band above each row; pulse and waveform included in extent.
    extents=[(min(0.,float(lo)),max(10.,float(hi))) for lo,hi in extents]
    req(len(extents)==5 and np.isfinite(extents).all(),'EXTENTS')
    heights=[hi-lo+2*STROKE_PAD+LABEL_GAP+LABEL_BAND for lo,hi in extents]
    required=sum(heights)+4*ROW_GAP;available=HIGH-LOW
    if required>available+1e-9:raise LayoutBlocked(f'A4_REQUIRED_MM={required:.6f} AVAILABLE_MM={available:.6f}')
    extra=max(0.,available-required)/5.; top=HIGH;out=[]
    for i,((lo,hi),h) in enumerate(zip(extents,heights)):
        # Extra space evenly distributed among five rows, not by scaling data.
        band_top=top;label_bottom=band_top-LABEL_BAND
        base=label_bottom-LABEL_GAP-STROKE_PAD-extra/2-hi
        bottom=base+lo-STROKE_PAD-extra/2
        out.append(dict(row=i+1,baseline_mm=base,label_bottom_mm=label_bottom,label_top_mm=band_top,lower_mm=bottom,upper_mm=band_top,trace_min_mm=base+lo,trace_max_mm=base+hi,amplitude_min_mm=lo,amplitude_max_mm=hi))
        top=bottom-ROW_GAP
    req(abs(out[-1]['lower_mm']-LOW)<1e-7,'PACKING_IDENTITY')
    return out,required

def figure(a,n):
    rr=segments(a);ext=[(min(float(v.min()) for _,_,v in r),max(float(v.max()) for _,_,v in r)) for r in rr]; pp,required=plan(ext)
    fig=plt.figure(figsize=(PAGE[0]/25.4,PAGE[1]/25.4),dpi=DPI,facecolor='white');ax=fig.add_axes([0,0,1,1],frameon=False);ax.set(xlim=(0,PAGE[0]),ylim=(0,PAGE[1]));ax.set_axis_off();ax.set_autoscale_on(False)
    try:
        for step,col,lw in ((1,'#f5d5d5',.20),(5,'#e4aaaa',.36)):
            seg=[[(x,10),(x,200)] for x in range(10,286,step)]+[[(10,y),(285,y)] for y in range(10,201,step)]
            ax.add_collection(LineCollection(seg,colors=col,linewidths=lw,zorder=0))
        texts=[];wave=[];pulses=[]
        for i,(r,p) in enumerate(zip(rr,pp)):
            y=p['baseline_mm'];px=np.array([12,14,14,19,19,23],float);py=y+np.array([0,0,10,10,0,0],float)
            line,=ax.plot(px,py,color='#171717',lw=.65,zorder=2,clip_on=False);line.get_path().should_simplify=False;pulses.append((i,px,py))
            for lead,x,v in r:
                yy=y+v;line,=ax.plot(x,yy,color='#171717',lw=.65,zorder=3,clip_on=False,solid_capstyle='round');line.get_path().should_simplify=False
                req(np.allclose(line.get_ydata()-y,v,rtol=0,atol=1e-12) and np.array_equal(line.get_xdata(),x),'TRACE_VALUES_CHANGED')
                wave.append((i,lead,x,yy));text=ax.text(x[0]+1,(p['label_bottom_mm']+p['label_top_mm'])/2,lead,fontsize=8.2,fontfamily='DejaVu Sans',fontweight='normal',ha='left',va='center',color='#222222',zorder=4);texts.append((i,lead,text))
        for j in (1,2,3):
            x=25.+62.5*j
            for p in pp[:3]:ax.plot([x,x],[p['baseline_mm']-1,p['baseline_mm']+1],lw=.35,color='#999999',zorder=1)
        footer=old.FOOTER.format(n);ft=ax.text(PAGE[0]/2,5,footer,ha='center',va='center',fontsize=8,fontfamily='DejaVu Sans',color='#333333');fig.canvas.draw();rend=fig.canvas.get_renderer();inv=ax.transData.inverted()
        def box(t):
            q=inv.transform(t.get_window_extent(rend).get_points());return tuple(q.ravel())
        def inside(x,y,p):return x.min()-STROKE_PAD>=10 and x.max()+STROKE_PAD<=285 and y.min()-STROKE_PAD>=p['lower_mm']-1e-8 and y.max()+STROKE_PAD<=p['label_bottom_mm']-LABEL_GAP+1e-8
        for i,lead,x,y in wave:req(inside(x,y,pp[i]),'WAVEFORM_BOUNDS '+lead)
        for i,x,y in pulses:req(inside(x,y,pp[i]),'PULSE_BOUNDS')
        # Entire wave envelope is separated vertically from labels and other rows.
        min_text_clearance=1e9; bxs=[]
        for i,lead,t in texts:
            l,b,r,u=box(t);p=pp[i];req(l>=10 and r<=285 and b>=p['label_bottom_mm']-1e-8 and u<=p['label_top_mm']+1e-8,'LABEL_BAND '+lead)
            min_text_clearance=min(min_text_clearance,b-p['trace_max_mm']-STROKE_PAD);bxs.append((l,b,r,u))
        for k,(l,b,r,u) in enumerate(bxs):
            for l2,b2,r2,u2 in bxs[k+1:]:req(not(l<r2 and l2<r and b<u2 and b2<u),'TEXT_TEXT_OVERLAP')
        req(box(ft)[1]>0 and box(ft)[3]<LOW,'FOOTER_BOUNDS');req(min_text_clearance>=LABEL_GAP-1e-8,'TEXT_TRACE_CLEARANCE')
        min_row_clearance=min(pp[i]['trace_min_mm']-pp[i+1]['trace_max_mm']-2*STROKE_PAD for i in range(4));req(min_row_clearance>0,'ROW_TRACE_OVERLAP')
        coords=ax.transData.transform([[0,0],[25,0],[0,10]])*25.4/fig.dpi;scale=[float(coords[1,0]-coords[0,0]),float(coords[2,1]-coords[0,1])];req(np.allclose(scale,[25,10],rtol=0,atol=1e-8),'SCALE');req(np.allclose(fig.get_size_inches()*25.4,PAGE,rtol=0,atol=1e-8),'PAGE')
        req([t.get_text() for t in ax.texts]==[lead for _,lead,_ in texts]+[footer],'TEXT_SCOPE')
        audit=dict(case=n,status='GEOMETRY_PASS',required_height_mm=required,available_height_mm=HIGH-LOW,min_label_trace_clearance_mm=min_text_clearance,min_row_trace_clearance_mm=min_row_clearance,scale_x_mm_per_s=scale[0],scale_y_mm_per_mV=scale[1],waveform_segments=len(wave),waveform_points=sum(len(x) for _,_,x,_ in wave),clipping=0,row_overlap=0,label_overlap=0,rows=pp)
        return fig,audit
    except BaseException:plt.close(fig);raise

def render(selected,out):
    audits=[];success=0;pdf=out/'preview.pdf'
    with matplotlib.rc_context({'savefig.bbox':None,'savefig.pad_inches':0,'pdf.fonttype':42,'pdf.use14corefonts':False,'path.simplify':False}):
        with PdfPages(pdf,metadata={'Title':'ECG rendering preview HF2','Author':'','Subject':'','Keywords':'','Creator':'T10C0-HF2','CreationDate':None,'ModDate':None}) as doc:
            for n,(_,a) in enumerate(selected,1):
                try:fig,info=figure(a,n)
                except LayoutBlocked as e:
                    audits.append(dict(case=n,status='BLOCKED_A4_LAYOUT',reason=str(e)));log('T10C0_HF2_CASE_BLOCKED',n,str(e));continue
                try:
                    name=f'preview_{n:02d}.png';p=out/name;fig.savefig(p,dpi=DPI,bbox_inches=None,pad_inches=0,metadata={'Software':'T10C0-HF2'});doc.savefig(fig,bbox_inches=None,pad_inches=0)
                    with Image.open(p) as im:
                        req(np.max(np.abs(np.array(im.size)-np.array(PAGE)*DPI/25.4))<=1,'PNG_SIZE');req(all(abs(x-DPI)<.1 for x in im.info.get('dpi',(0,0))),'PNG_DPI');req(set(im.info)<= {'Software','dpi'},'PNG_METADATA')
                    success+=1;info['pdf_page']=success;info['file']=name;audits.append(info);log('T10C0_HF2_CASE_PASS',n,'HEIGHT_REQUIRED_MM='+f"{info['required_height_mm']:.3f}",'LABEL_CLEAR_MM='+f"{info['min_label_trace_clearance_mm']:.3f}",'ROW_CLEAR_MM='+f"{info['min_row_trace_clearance_mm']:.3f}",'CLIP=0 OVERLAP=0 SCALE=25/10')
                finally:plt.close(fig)
    if success:
        b=pdf.read_bytes();boxes=re.findall(rb'/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]',b);req(len(re.findall(rb'/Type\s*/Page\b',b))==success and len(boxes)==success,'PDF_PAGES');req(all(np.allclose(np.array([float(x),float(y)])*25.4/72,PAGE,atol=1e-6) for x,y in boxes),'PDF_SIZE')
    return audits,success

def selftest():
    t=np.arange(5000)/500.;a=np.tile((.15*np.sin(2*np.pi*t)+.06*np.cos(2*np.pi*6*t))[:,None],(1,12));b=a.copy();b[3800,9]=3.8;b[3900,9]=-0.8;b[3900,10]=2.5;b[2600,8]=2.4;b[2700,8]=-1.2
    for i,z in enumerate((a,b),1):
        fig,info=figure(z,i);assert info['waveform_points']==25000 and info['min_label_trace_clearance_mm']>=1;plt.close(fig)
    c=a.copy();c[3800,9]=30
    try:figure(c,1);raise AssertionError('layout should block')
    except LayoutBlocked:pass
    with tempfile.TemporaryDirectory() as d:
        audit,count=render([('synthetic',a),('synthetic',b),('synthetic',c),('synthetic',a),('synthetic',a)],Path(d));assert count==4 and audit[2]['status']=='BLOCKED_A4_LAYOUT'
    log('T10C0_HF2_SELFTEST_PASS TRACE_VALUES=YES LABEL_BANDS=YES HIGH_AMPLITUDE=YES A4_BLOCK=YES PNG_PDF=YES')

def run(root):
    import wfdb
    req(root.name=='NCHU_5090_A03','PROJECT_ROOT');out=root/'outputs/T10C0/HF2';report=root/'reports/NCHU_5090_A03-T10C0_HF2_REPORT.md';req(not out.exists() and not report.exists(),'OUTPUT_EXISTS_STOP');req(out.parent.resolve()==out.parent.absolute() and report.parent.resolve()==report.parent.absolute(),'OUTPUT_PARENT_ALIAS')
    snap,expected=old_receipts(root);snap.update(old.frozen(root));folder=root/'outputs/T04';raw=root.parent/'Shared_Data/raw/LSAS-ECG_ecg-arrhythmia_v1.0.0';req(raw.is_dir() and raw.resolve()==raw.absolute(),'RAW_ROOT')
    aa=old.rows(folder/'scores_lsas_audit.csv',('record_id','batch_1','category_v2'));ss=old.rows(folder/'a4_split_manifest.csv',('record_id','batch_1','category_v2','set_type','split_a4'));req(sum(r['split_a4']=='test' for r in ss)==4895,'TEST_COUNT');ids=old.candidates(aa,ss);req(len(ids)==22605,'CANDIDATE_COUNT_DRIFT');selected,reasons=old.select(raw,ids,wfdb);req(digest_ids(selected)==expected,'ORDERED_SELECTED_IDS_DRIFT');req(dict(reasons)=={'DX_NOT_MATCHED':44},'SELECTION_SKIP_DRIFT');log('T10C0_HF2_SAME_FIVE_IDS_PASS',expected,'A4_TEST_WAVEFORMS_READ=0 P5_GROUP_OVERLAP=0')
    out.mkdir(exist_ok=False);audits,count=render(selected,out);(out/'geometry_audit.json').write_text(json.dumps(audits,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
    with (out/'case_audit.csv').open('x',encoding='utf-8',newline='') as f:
        cols=['case','status','file','pdf_page','required_height_mm','available_height_mm','min_label_trace_clearance_mm','min_row_trace_clearance_mm','scale_x_mm_per_s','scale_y_mm_per_mV','waveform_segments','waveform_points','clipping','row_overlap','label_overlap','reason'];w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(audits)
    req(all(old.sha(p)==h for p,h in snap.items()),'FROZEN_DRIFT');files=sorted(out.iterdir());m=out/'MANIFEST.sha256';m.write_text(''.join(f'{old.sha(p)}  {p.name}\n' for p in files),encoding='ascii',newline='\n');mh=old.sha(m)
    lines=['# T10C0-HF2 rendering geometry audit',f'UTC: {datetime.now(timezone.utc).isoformat()}',f'Original manifest SHA-256: {PIN_OLD}',f'Ordered selection digest: {expected}',f'HF2 manifest SHA-256: {mh}',f'Geometry passed: {count}/5. Visual review pending. No test reads. Original files unchanged.','Paper A4, 25 mm/s, 10 mm/mV; same sequential 2.5 s segments and 10 s II/V1; per-lead median only. Dedicated label bands; no adaptive gain.','If any case cannot fit A4, no clipped image is emitted for that case. Additional pages require approval.','']
    for info in audits:lines.append(f"- Case {info['case']}: {info['status']}; "+(info.get('reason') or f"required {info['required_height_mm']:.3f} mm; label clearance {info['min_label_trace_clearance_mm']:.3f} mm; row clearance {info['min_row_trace_clearance_mm']:.3f} mm"))
    report.open('x',encoding='utf-8',newline='\n').write('\n'.join(lines)+'\n');log('T10C0_HF2_MANIFEST_SHA256',mh);log('T10C0_HF2_'+('PASS' if count==5 else 'FAIL_LAYOUT_REVIEW_REQUIRED'),f'GEOMETRY_PASS={count}/5 PDF_PAGES={count} SAME_IDS=YES A4_TEST_WAVEFORMS_READ=0 FROZEN_UNCHANGED=YES VISUAL_APPROVAL=PENDING');return count==5

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--project-root');args=p.parse_args()
    try:
        if args.self_test:selftest()
        else:req(args.project_root,'ROOT_REQUIRED');sys.exit(0 if run(Path(args.project_root).resolve()) else 3)
    except Exception:traceback.print_exc();log('T10C0_HF2_FAIL PARTIAL_OUTPUT_PRESERVED=YES');sys.exit(2)
