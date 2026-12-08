"""R1 geometry-only renderer, exact output-vector and raster QC."""
import math,re
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
from scipy.ndimage import maximum_filter
import t10c0_hf3 as hf
import t10c0_preview as old
import t10c_stage as s

PAD=.35; GAP=.5; BAND=3.5; LG=1.; LOW=8.; HIGH=204.; MM=72/25.4
PULSE=np.array([[12,0],[14,0],[14,10],[19,10],[19,0],[23,0]],float)
RC={'savefig.bbox':None,'savefig.pad_inches':0,'pdf.fonttype':42,'pdf.use14corefonts':False,'path.simplify':False}
def req(ok,msg):s.req(ok,'R1_'+msg)
def segments(a,allow_v6=False):
    req(a.shape==(5000,12),'SHAPE');j=old.LEADS.index('V6')
    req(np.isfinite(np.delete(a,j,axis=1)).all(),'OTHER_NONFINITE')
    if allow_v6: req(np.isfinite(a[3750:,j]).all() and not np.isinf(a[:,j]).any(),'V6_DISPLAY_NONFINITE')
    else:req(np.isfinite(a).all(),'NONFINITE')
    med=np.median(a,axis=0);med[j]=np.median(a[np.isfinite(a[:,j]),j])
    rr=[]
    for i,leads in enumerate(old.LAYOUT):
        row=[]
        for k,l in enumerate(leads):
            lo=k*1250 if i<3 else 0;hi=lo+(1250 if i<3 else 5000);v=a[lo:hi,old.LEADS.index(l)]
            req(np.isfinite(v).all(),'DISPLAY_NONFINITE');row.append((l,25+np.arange(lo,hi)/20.,10*(v-med[old.LEADS.index(l)])))
        rr.append(row)
    return rr

def blocks(rr,compact):
    result=[]
    for row in rr:
        lo=min(0.,*(v.min() for _,x,v in row));hi=max(10.,*(v.max() for _,x,v in row))
        if compact:
            # Only vertical text shifts: conservative 10 mm label footprint (actual bbox checked).
            centers=[max(0.,float(v[(x>=x[0])&(x<=x[0]+11)].max()))+PAD+LG+BAND/2 for _,x,v in row]
        else:centers=[hi+PAD+LG+BAND/2]*len(row)
        result.append(dict(lo=float(lo)-PAD,hi=max(float(hi)+PAD,max(centers)+BAND/2),centers=centers,span=float(hi-lo)))
    return result

def need(bb):return sum(z['hi']-z['lo'] for z in bb)+GAP*(len(bb)-1)
def pack(bb,height):
    cap=height-14.;n=need(bb);req(n<=cap+1e-8,'LAYOUT_CAPACITY');extra=max(0.,cap-n)/len(bb);top=height-6.;p=[]
    for z in bb:
        base=top-extra/2-z['hi'];p.append(dict(base=base,centers=[base+c for c in z['centers']]));top=base+z['lo']-extra/2-GAP
    req(abs(top+GAP-LOW)<1e-7,'PACK_IDENTITY');return p

def partitions(bb):
    dp={0:[]}
    for j in range(1,len(bb)+1):
        opts=[dp[i]+[(i,j)] for i in range(j) if i in dp and need(bb[i:j])<=196+1e-8]
        if opts:dp[j]=min(opts,key=lambda q:(len(q),max(need(bb[i:j]) for i,j in q),q))
    req(len(bb) in dp,'SINGLE_ROW_TOO_TALL');return dp[len(bb)]

def footer(code,page=None,total=None):return f'{code} | Page {page}/{total}' if page is not None else f'{code} | 25 mm/s | 10 mm/mV | 500 Hz | unfiltered'
def metadata(code):return {'Title':'ECG '+code,'Author':'','Subject':'','Keywords':'','Creator':'ECG renderer','CreationDate':None,'ModDate':None}

def fig_page(rr,pp,h,code,ft):
    fig=plt.figure(figsize=(297/25.4,h/25.4),dpi=300,facecolor='white');ax=fig.add_axes([0,0,1,1],frameon=False);ax.set(xlim=(0,297),ylim=(0,h));ax.set_axis_off();ax.set_autoscale_on(False)
    try:
        for step,col,lw in ((1,'#f5d5d5',.20),(5,'#e4aaaa',.36)):
            grid=[[(x,LOW),(x,h-6)] for x in range(10,286,step)]+[[(10,y),(285,y)] for y in range(8,int(h-6)+1) if y%step==0];ax.add_collection(LineCollection(grid,colors=col,linewidths=lw,zorder=0))
        ww=[];pulses=[];texts=[]
        for i,(row,z) in enumerate(zip(rr,pp)):
            base=z['base'];p=PULSE+[0,base];pulses.append(p);ax.plot(*p.T,color='#171717',lw=.65,zorder=2,clip_on=False)[0].get_path().should_simplify=False
            for (l,x,v),cy in zip(row,z['centers']):
                y=base+v;w=np.column_stack([x,y]);ww.append(w);ax.plot(x,y,color='#171717',lw=.65,zorder=3,clip_on=False,solid_capstyle='round')[0].get_path().should_simplify=False
                texts.append((i,l,ax.text(x[0]+1,cy,l,fontsize=8.2,fontfamily='DejaVu Sans',fontweight='normal',ha='left',va='center',color='#222222',zorder=4)))
            if len(row)==4:
                for j in (1,2,3):
                    x=25+62.5*j;ax.plot([x,x],[base-1,base+1],lw=.35,color='#999999',zorder=1)
        f=ax.text(148.5,4,ft,ha='center',va='center',fontsize=8,fontfamily='DejaVu Sans',color='#333333');fig.canvas.draw();inv=ax.transData.inverted();rend=fig.canvas.get_renderer()
        def bbox(t):return inv.transform(t.get_window_extent(rend).get_points()).ravel()
        boxes=[bbox(t) for _,_,t in texts];fb=bbox(f);req(fb[1]>0 and fb[3]<LOW,'FOOTER_BOUNDS')
        allpaths=ww+pulses
        for a in allpaths: req(a[:,0].min()-PAD>=10 and a[:,0].max()+PAD<=285 and a[:,1].min()-PAD>=LOW-1e-7 and a[:,1].max()+PAD<=h-6+1e-7,'CLIPPING')
        for (i,l,t),b in zip(texts,boxes):
            req(b[0]>=10 and b[2]<=285 and b[1]>=LOW and b[3]<=h-6 and b[3]-b[1]<=BAND+1e-7 and b[2]-b[0]<=10,'LABEL_BOUNDS')
            for a in allpaths:
                # include endpoints of every potentially intersecting line segment
                m=(np.minimum(a[:-1,0],a[1:,0])<=b[2]+PAD)&(np.maximum(a[:-1,0],a[1:,0])>=b[0]-PAD)
                if m.any():req(not np.any((np.minimum(a[:-1,1],a[1:,1])[m]<=b[3]+PAD)&(np.maximum(a[:-1,1],a[1:,1])[m]>=b[1]-PAD)),'LABEL_TRACE_OVERLAP '+l)
        for i,b in enumerate(boxes):
            for c in boxes[i+1:]:req(not(b[0]<c[2] and c[0]<b[2] and b[1]<c[3] and c[1]<b[3]),'LABEL_LABEL_OVERLAP')
        k=0;bounds=[]
        for i,row in enumerate(rr):
            paths=ww[k:k+len(row)]+[pulses[i]];k+=len(row);bounds.append((min(a[:,1].min() for a in paths)-PAD,max(a[:,1].max() for a in paths)+PAD))
        req(all(a[0]>b[1] for a,b in zip(bounds,bounds[1:])),'ROW_OVERLAP')
        return fig,dict(waves=ww,pulses=pulses,labels=[l for _,l,_ in texts],footer=ft,height=h,boxes=boxes)
    except BaseException:plt.close(fig);raise

def pdf_pages(path):
    # Parse emitted vectors using the pinned HF3 parser, and validate dimensions separately with PDFium.
    import pypdfium2 as pdfium
    d=pdfium.PdfDocument(str(path));sizes=[tuple(np.array(d[i].get_size())/MM) for i in range(len(d))];d.close()
    saved=hf.PAGE
    try:
        req(all(np.allclose(z,sizes[0],atol=1e-4,rtol=0) for z in sizes),'MIXED_PAGE_SIZE')
        # PDFium uses float32 sizes, but HF3 parser requires exact MediaBox.
        mb=re.findall(rb'/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]',path.read_bytes());req(len(mb)==len(sizes),'MEDIABOX_COUNT')
        exact=np.array([float(v) for v in mb[0]])/MM;hf.PAGE=tuple(exact);streams=hf.pdf_streams(path)
    finally:hf.PAGE=saved
    req(len(streams)==len(sizes),'PDF_PAGE_COUNT');return sizes,[hf.pdf_paths(z) for z in streams]

def pdf_check(path,expect,code):
    import pypdfium2 as pdfium
    sizes,paths=pdf_pages(path);req(len(paths)==len(expect),'PAGE_COUNT');err=0.;n=0;pn=0
    with pdfium.PdfDocument(str(path)) as d:
        meta=d.get_metadata_dict();req(meta.get('Title')=='ECG '+code and meta.get('Creator')=='ECG renderer' and all(not meta.get(k) for k in ('Author','Subject','Keywords','CreationDate','ModDate')) and re.fullmatch(r'Matplotlib pdf backend v[0-9.]+',meta.get('Producer','')),'PDF_METADATA')
        for i,(z,(pp,ww),e) in enumerate(zip(sizes,paths,expect)):
            req(np.allclose(z,[297,e['height']],atol=1e-4,rtol=0),'PDF_SCALE');req(len(pp)==len(e['pulses']) and len(ww)==len(e['waves']),'PDF_PATH_COUNT')
            for a,b in zip(pp+ww,e['pulses']+e['waves']):
                req(a.shape==b.shape,'PDF_POINT_COUNT');v=float(np.max(np.abs(a-b)));err=max(err,v);req(v<=1e-5,'PDF_VECTOR_MISMATCH')
            page=d[i];tp=page.get_textpage();txt=tp.get_text_range();tp.close();page.close();req(Counter(txt.split())==Counter((' '.join(e['labels'])+' '+e['footer']).split()),'PDF_TEXT_LEAK')
            n+=sum(map(len,ww));pn+=len(pp)
    return dict(points=n,pulses=pn,max_error_mm=err,pages=len(expect))

def raster_check(png,pdf,page=0,dpi=300):
    import pypdfium2 as pdfium
    with pdfium.PdfDocument(str(pdf)) as d:
        pg=d[page];w,h=pg.get_size();bmp=pg.render(scale=dpi/72);im=bmp.to_pil().convert('L');bmp.close();pg.close()
    with Image.open(png) as src:
        req(set(src.info)<={'Software','dpi'} and src.info.get('Software')=='ECG renderer' and all(abs(q-300)<.1 for q in src.info.get('dpi',(0,0))),'PNG_METADATA');req(np.max(np.abs(np.array(src.size)-np.array([w,h])*300/72))<=1.1,'PNG_DIMENSIONS');a=src.convert('L').resize(im.size,Image.Resampling.BILINEAR)
    aa=np.asarray(a)<130;bb=np.asarray(im)<130;req(aa.any() and bb.any(),'EMPTY_RASTER')
    def dil(x):return maximum_filter(x,size=7 if dpi==300 else 5,mode='constant',cval=False)
    q=min(float((aa&dil(bb)).sum()/aa.sum()),float((bb&dil(aa)).sum()/bb.sum()));req(q>=.97,'PNG_PDF_RASTER_MISMATCH '+str(q));return q

def save_png(fig,p):fig.savefig(p,dpi=300,bbox_inches=None,pad_inches=0,metadata={'Software':'ECG renderer'})
def render(rr,code,dest,compact_candidate):
    dest.mkdir();b=blocks(rr,True);base=blocks(rr,False);single=compact_candidate and need(b)<=196+1e-8
    # Full-row envelopes retained; only local label height changes in compact mode.
    if single:buse=b;h=210;parts=[(0,5)]
    else:buse=base;h=max(210,math.ceil(need(base)+14));parts=partitions(base)
    # If compact verification fails, do not release a questionable figure: retry standard tall mode.
    with matplotlib.rc_context(RC):
        if single:
            try:fig,e=fig_page(rr,pack(buse,h),h,code,footer(code))
            except RuntimeError:
                single=False;buse=base;h=max(210,math.ceil(need(base)+14));parts=partitions(base);fig,e=fig_page(rr,pack(buse,h),h,code,footer(code))
        else:fig,e=fig_page(rr,pack(buse,h),h,code,footer(code))
        png=dest/(code+'.png');ref=dest/(code+'_screen.pdf');printpdf=dest/(code+'.pdf')
        try:save_png(fig,png);fig.savefig(ref,metadata=metadata(code));v=pdf_check(ref,[e],code);q=raster_check(png,ref)
        finally:plt.close(fig)
        ex=[];qprint=[]
        if single:
            printpdf.write_bytes(ref.read_bytes());ex=[e];qprint=[q]
        else:
            with PdfPages(printpdf,metadata=metadata(code)) as doc:
                for i,(lo,hi) in enumerate(parts,1):
                    fig,z=fig_page(rr[lo:hi],pack(base[lo:hi],210),210,code,footer(code,i,len(parts)))
                    try:doc.savefig(fig,bbox_inches=None,pad_inches=0);save_png(fig,dest/f'print_{i:02d}.png');ex.append(z)
                    finally:plt.close(fig)
            for i in range(len(parts)):qprint.append(raster_check(dest/f'print_{i+1:02d}.png',printpdf,i))
        p=pdf_check(printpdf,ex,code);req(v['points']==p['points']==25000 and v['pulses']==p['pulses']==5,'TOTAL_COUNTS')
    return dict(status='PASS',mode='single' if single else 'tall',height_mm=h,print_pages=len(parts),screen_vector=v,print_vector=p,raster_match=q,print_raster_match=min(qprint),compact_required_mm=need(b),standard_required_mm=need(base),partitions=parts)
