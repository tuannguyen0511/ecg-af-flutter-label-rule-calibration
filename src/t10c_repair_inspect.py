"""T10C read-only failure inspection. No sample change, no renderer change or release."""
import argparse,csv,json,re,sys,traceback
from pathlib import Path
from collections import Counter
import numpy as np
import t10c_stage as s
import t10c0_hf3 as hf
import t10c0_preview as old
PIN='7d13950f825f3feca7b2f7d4a90336761e59c656fd22ee8bde8b7b7463905fd8'
LOCK='3900823766330ea154b879c1c4607e580d9ad3ee211fe4aa9f29cddebc218d3a'
BLOCKS={'J9J769':249.780,'SWMY4N':214.185,'CZC8KE':204.600,'VH73PQ':214.810,'2V4A3A':201.960,'XLW2CV':236.610,'AJFXQZ':237.380,'22LJP3':204.320,'2AMA8J':268.290,'3KNV3M':550.860,'ESZYXJ':259.920,'ZBTBFC':222.120,'3P2MQ7':231.300,'ZZ8BG6':222.080,'83PM7P':198.610,'XK9TX4':199.440,'JVNQPJ':225.390,'6VKDRF':243.930,'6YZNVM':225.290,'G23LSY':212.940,'VKP3H7':227.500,'8J7GD6':199.910,'JDPUVL':212.810,'ZVDCPX':398.690,'X9VYPA':215.290,'6VK8TX':212.870,'WRDW9G':213.670,'FN6EG3':238.350}
READ='SNBPH4'

def req(v,m):s.req(v,'REPAIR_INSPECT_'+m)
def metrics(a):
    rr=hf.segments(a); rows=[]
    for i,r in enumerate(rr,1):
        parts=[dict(lead=l,min_mm=float(v.min()),max_mm=float(v.max()),points=len(v)) for l,x,v in r]
        lo=min(0.,*(p['min_mm'] for p in parts));hi=max(10.,*(p['max_mm'] for p in parts))
        span=hi-lo;rows.append(dict(row=i,min_mm=lo,max_mm=hi,span_mm=span,segments=parts,hf3_block_mm=span+2*hf.STROKE_PAD+hf.LABEL_GAP+hf.LABEL_BAND))
    required=sum(r['hf3_block_mm'] for r in rows)+4*hf.ROW_GAP
    # Exact minimum contiguous page partition with original row-envelope constraints.
    # This is a layout proposal, not an authorized rendering or proof of print quality.
    cap=hf.HIGH-hf.LOW
    dp={0:[]}
    for j in range(1,6):
        options=[]
        for i in range(j):
            h=sum(r['hf3_block_mm'] for r in rows[i:j])+(j-i-1)*hf.ROW_GAP
            if i in dp and h<=cap+1e-9:options.append(dp[i]+[dict(rows=list(range(i+1,j+1)),required_mm=h)])
        if options:dp[j]=min(options,key=lambda p:(len(p),max(x['required_mm'] for x in p)))
    # With fixed shared baselines, strict vertical row envelopes, no annotation or margins:
    # an envelope-only bound, NOT a lower bound for every conceivable layout.
    envelope=sum(r['span_mm'] for r in rows)
    return dict(required_height_mm=required,envelope_only_mm=envelope,available_mm=cap,rows=rows,contiguous_a4_proposal=dp.get(5),single_row_too_tall=[r['row'] for r in rows if r['hf3_block_mm']>cap],classification='ENVELOPE_EXCEEDS_PAGE' if envelope>210 else 'OPTIMIZATION_CANDIDATE')

def array_info(a,names):
    if a is None:return {'present':False}
    a=np.asarray(a); finite=np.isfinite(a);result=dict(present=True,shape=list(a.shape),dtype=str(a.dtype),nonfinite=int((~finite).sum()),nan=int(np.isnan(a).sum()),posinf=int(np.isposinf(a).sum()),neginf=int(np.isneginf(a).sum()),channels=[])
    if a.ndim==2:
        for j in range(a.shape[1]):
            bad=np.flatnonzero(~finite[:,j]);good=a[finite[:,j],j]; result['channels'].append(dict(channel=j,lead=str(names[j]) if j<len(names) else None,nonfinite=len(bad),first_nonfinite_sample=int(bad[0]) if len(bad) else None,last_nonfinite_sample=int(bad[-1]) if len(bad) else None,finite_min=float(good.min()) if len(good) else None,finite_max=float(good.max()) if len(good) else None))
    return result

def inspect_read(raw,rid,allowed,test,wfdb):
    req(rid in allowed and rid not in test and old.RID.fullmatch(rid),'UNAUTHORIZED_WAVEFORM')
    p=s.safe(raw,rid);files={}
    for ext in ('.hea','.mat'):
        q=p.with_suffix(ext);req(q.is_file() and q.resolve()==q.absolute(),'RAW_FILE_MISSING_OR_ALIAS');files[ext]={'sha256':s.sha(q),'bytes':q.stat().st_size}
    h=wfdb.rdheader(str(p));req(h.file_name and all(z==p.name+'.mat' for z in h.file_name),'HEADER_FILE_SCOPE')
    result=dict(files=files,header=dict(fs=float(h.fs),n_sig=int(h.n_sig),sig_len=int(h.sig_len),lead_names=list(h.sig_name),units=list(h.units),fmt=list(h.fmt)),reads={})
    for physical in (True,False):
        k='physical' if physical else 'digital'
        try:
            r=wfdb.rdrecord(str(p),physical=physical);result['reads'][k]=array_info(r.p_signal if physical else r.d_signal,r.sig_name)
        except Exception as e:result['reads'][k]={'error_type':type(e).__name__}
    result['raw_files_unchanged']=all(s.sha(p.with_suffix(ext))==x['sha256'] for ext,x in files.items());req(result['raw_files_unchanged'],'RAW_DRIFT');return result

def run(root):
    import wfdb
    req(root.name=='NCHU_5090_A03','ROOT');out=root/'outputs/T10C';dest=out/'repair_inspection';req(not dest.exists(),'OUTPUT_EXISTS');req(not (out/'reader_package').exists() and not (out/'reader_package.zip').exists(),'RELEASE_EXISTS')
    snap=s.verify_manifest(out,PIN);lock=out/'private/SELECTION_LOCK.json';key=out/'private/key_DO_NOT_SHARE.csv';req(s.sha(lock)==LOCK,'LOCK_PIN');lk=json.loads(lock.read_text(encoding='utf-8'));req(s.sha(key)==lk['key_sha256'],'KEY_PIN')
    for rel,h in lk['dependencies'].items():
        p=s.safe(root,rel);req(p.is_file() and s.sha(p)==h,'DEPENDENCY_DRIFT');snap[p]=h
    report=root/'reports/NCHU_5090_A03-T10C_REPORT.md';req(report.is_file() and PIN in report.read_text(encoding='utf-8-sig'),'REPORT_PIN');snap[report]=s.sha(report)
    selected=old.rows(key,s.KEYCOLS);split=old.rows(root/'outputs/T04/a4_split_manifest.csv',('record_id','batch_1','category_v2','split_a4','set_type'));ss=old.unique(split);s.validate_sample(selected,ss)
    test={k for k,v in ss.items() if v['split_a4']=='test'};req(len(test)==4895 and s.blobsha(('\n'.join(sorted(test))+'\n').encode())==lk['test_ids_sha256'],'TEST_LOCK')
    codes={r['code']:r for r in selected};qc=out/'quality_control';failed=old.rows(qc/'failed_cases.csv',('code','status','reason'));req(len(failed)==29 and {r['code'] for r in failed}==set(BLOCKS)|{READ},'FAILED_CODE_SET')
    for row in selected:
        code=row['code'];g=s.verify_case(out/'staging'/code,code,LOCK);expected='BLOCKED_LAYOUT' if code in BLOCKS else 'READ_FAILED' if code==READ else 'PASS';req(g['status']==expected,'CASE_STATUS_DRIFT')
    allowed={codes[c]['record_id'] for c in set(BLOCKS)|{READ}};req(len(allowed)==29 and not allowed&test,'READ_SCOPE');raw=root.parent/'Shared_Data/raw/LSAS-ECG_ecg-arrhythmia_v1.0.0';req(raw.is_dir() and raw.resolve()==raw.absolute(),'RAW_ROOT')
    print('T10C_REPAIR_INSPECT_PREFLIGHT_PASS FAILED=29 PASS_PRESERVED=171 TEST_WAVEFORMS_READ=0',flush=True)
    results=[]
    for c in sorted(BLOCKS):
        a=s.read_signal(raw,codes[c]['record_id'],allowed,test,wfdb);receipt=json.loads((out/'staging'/c/'receipt.json').read_text(encoding='utf-8'));req(s.blobsha(np.ascontiguousarray(a,dtype='<f8').tobytes())==receipt['waveform_mV_sha256'],'SIGNAL_HASH_DRIFT '+c)
        z=metrics(a);req(abs(z['required_height_mm']-BLOCKS[c])<1e-5,'HEIGHT_DRIFT '+c);z['code']=c;results.append(z);print('T10C_REPAIR_LAYOUT',c,'REQUIRED_MM',z['required_height_mm'],'ENVELOPE_MM',z['envelope_only_mm'],'PROPOSED_PAGES',len(z['contiguous_a4_proposal']) if z['contiguous_a4_proposal'] else 'NA',flush=True)
    read=inspect_read(raw,codes[READ]['record_id'],allowed,test,wfdb);read['code']=READ;print('T10C_REPAIR_READ_DIAGNOSTIC',READ,json.dumps(read['reads'],allow_nan=False),flush=True)
    req(all(s.sha(p)==h for p,h in snap.items()),'FROZEN_DRIFT');dest.mkdir();s.write_once(dest/'layout_detail.json',s.jblob(results));s.write_once(dest/'read_diagnostic.json',s.jblob(read));cols=['code','required_height_mm','envelope_only_mm','available_mm','classification','proposed_pages','single_row_too_tall'];summary=[dict(z,proposed_pages=len(z['contiguous_a4_proposal']) if z['contiguous_a4_proposal'] else 'NA',single_row_too_tall=';'.join(map(str,z['single_row_too_tall']))) for z in results];s.write_once(dest/'layout_summary.csv',s.cblob(summary,cols));manifest=''.join(f'{s.sha(p)}  {p.name}\n' for p in sorted(dest.iterdir()));s.write_once(dest/'MANIFEST.sha256',manifest.encode());print('T10C_REPAIR_INSPECT_PASS BLOCKED_INSPECTED=28 READ_FAILED_INSPECTED=1 PASS_PRESERVED=171 TEST_WAVEFORMS_READ=0 FROZEN_UNCHANGED=YES RENDERED=0 RELEASE=BLOCKED MANIFEST_SHA256='+s.sha(dest/'MANIFEST.sha256'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',required=True);a=p.parse_args()
    try:run(Path(a.project_root).resolve())
    except Exception:traceback.print_exc();sys.exit(2)
