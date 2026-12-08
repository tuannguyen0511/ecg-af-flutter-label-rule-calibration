"""A10 aggregate-only sensitivity. No scoring, waveform or split parsing."""
import argparse,csv,hashlib,io,json,math,os,re,sys,traceback,subprocess
from pathlib import Path
sys.dont_write_bytecode=True
PINS={
'T05':'98e5b05fa003c45059b50ef0408674e7993605110bcb543f9002ead49a727d86',
'T09':'519a53d8e391d0b5a45ebaec72a72cd7779974938441201b90007a42c0985cc9',
'T12A':'fe7dc3f1d7ea24f513b050daad1c9e3dc72c519d58a774786815b9edd00d4860',
'T12B':'fba49c1da4f8e7649b5291ac4bd6f7a5a095d8c3cdfd0f6081cf4839050ef04b'}
SOURCE_PINS={'src/t09_pool.py':'3cfc4c370e1d84b76b4c249189284bb7c691bc9ba73f19d68aaac681986b069a','src/t09_common.py':'1a3b033f20571ed29abe450196a7d939dd30e856d720e38a7e0398712ccfa50c','src/t12b_analysis.py':'010cc6fba72ae68fdb54d7a48da0aced04dfd2e60eae3ed8f55097ac664eec8e'}
A10='plan/AMENDMENT_A10_LEAVE_ONE_COHORT_OUT.md'
CO=('LSAS','SPH','GEORGIA','MIMIC'); THREE=CO[:3]
MODELS=('M3','M3-CPSC','M4','M5'); ALLMODELS=('M1','M2',*MODELS)
SUMMARY='outputs/T12B/summary_all_models.csv'; H2='outputs/T09/h2_pooled.csv'; SECOND='outputs/T12B/pooled_secondary.csv'; H3='outputs/T12A/h3_result.csv'
IO={c: f'outputs/{folder}/{prefix}intercept_only_variant.csv' for c,folder,prefix in [('LSAS','T05',''),('SPH','T09','sph_'),('GEORGIA','T09','georgia_'),('MIMIC','T12A','mimic_')]}
ENDPOINT={c:f'outputs/{folder}/{prefix}primary_endpoint.csv' for c,folder,prefix in [('LSAS','T05',''),('SPH','T09','sph_'),('GEORGIA','T09','georgia_')]}
FOREST='outputs/T09/h2_forest_data.csv'; VAR='outputs/T12B/secondary_variances.csv'
AGG={SUMMARY,H2,SECOND,H3,FOREST,VAR,*IO.values(),*ENDPOINT.values()}
CONFIG={'project':'NCHU_5090_A03','task':'T14','status':'EXPLORATORY','reproduction_absolute_tolerance':1e-9,'method':'frozen_t09_pool.dl','k2_heterogeneity':'NA','m4_m5_pooling_cohorts':list(THREE),'a10_sha256_normalized':'91817403f71215e428c6fec1fb1eac4ce7b3be821565eebfacc7a8c1e419d0c1'}

def req(ok,msg):
    if not ok: raise RuntimeError('T14_'+msg)
def log(*a): print(*a,flush=True)
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def safe(root,rel):
    req(isinstance(rel,str) and rel and not rel.startswith('/') and '\\' not in rel and ':' not in rel and all(x not in ('','.','..') for x in rel.split('/')),'UNSAFE_PATH '+str(rel))
    p=root/rel
    req(p.resolve()==p.absolute() and p.is_file() and not p.is_symlink(),'MISSING_OR_ALIAS '+rel)
    return p
def new(p,b):
    with p.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
def csv_blob(rows):
    req(bool(rows),'EMPTY_OUTPUT');s=io.StringIO(newline='');w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows);return s.getvalue().encode('utf-8')
def read(root,rel,fields):
    req(rel in AGG,'NON_AGGREGATE_PARSE_DENIED '+rel)
    with safe(root,rel).open(encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f);req(r.fieldnames and len(r.fieldnames)==len(set(r.fieldnames)) and set(fields.split())<=set(r.fieldnames),'SCHEMA '+rel+' '+str(r.fieldnames));rows=list(r)
    req(rows and all(None not in x and None not in x.values() for x in rows),'BAD_CSV '+rel);return rows
def num(v):
    x=float(v);req(math.isfinite(x),'NONFINITE '+str(v));return x
def uniq(rows,keys):
    d={tuple(r[k] for k in keys):r for r in rows};req(len(d)==len(rows),'DUPLICATE '+str(keys));return d
def close(a,b,tol=1e-9):return abs(num(a)-num(b))<=tol

def verify(root,pins=PINS):
    snap={}
    for folder,pin in pins.items():
        rel=f'outputs/{folder}/MANIFEST.sha256';p=safe(root,rel);req(sha(p)==pin,'MANIFEST_PIN '+rel);snap[rel]=pin;seen=set()
        for line in p.read_text(encoding='utf-8-sig').splitlines():
            m=re.fullmatch(r'([a-fA-F0-9]{64})\s+\*?(.+)',line);req(m is not None,'MANIFEST_FORMAT '+rel)
            h,n=m[1].lower(),m[2].replace('\\','/');r=f'outputs/{folder}/{n}';req(r.casefold() not in seen and r!=rel,'MANIFEST_DUPLICATE '+r);seen.add(r.casefold());q=safe(root,r);req(sha(q)==h,'MANIFEST_MEMBER '+r);snap[r]=h
        req(seen,'EMPTY_MANIFEST '+rel);log('T14_MANIFEST_PIN_PASS',folder,pin,'members='+str(len(seen)))
    req(AGG<=set(snap),'UNMANIFESTED_REQUIRED_INPUTS '+str(sorted(AGG-set(snap))));return snap

def preflight(root):
    req(root.name==CONFIG['project'],'PROJECT_ROOT');snap=verify(root)
    for rel,h in SOURCE_PINS.items():req(sha(safe(root,rel))==h,'SOURCE_PIN '+rel);snap[rel]=h
    for rel in ('src/t14_run.py','tests/test_t14.py','configs/t14.yaml',A10):snap[rel]=sha(safe(root,rel))
    req(json.loads(safe(root,'configs/t14.yaml').read_text(encoding='utf-8-sig'))==CONFIG,'CONFIG_MISMATCH')
    # Normalize newline encoding only, never change plan text.
    text=safe(root,A10).read_text(encoding='utf-8-sig');req(digest(text.encode())==CONFIG['a10_sha256_normalized'],'A10_SPEC_MISMATCH')
    return snap

def check(root,snap):
    for rel,h in snap.items():req(sha(safe(root,rel))==h,'FROZEN_DRIFT '+rel)

def summary(root):
    rows=read(root,SUMMARY,'cohort model E CI_low_95 CI_high_95 variance status source');d=uniq(rows,('cohort','model'))
    req(all(c in (*CO,'POOLED_LSAS_SPH_GEORGIA') and m in ALLMODELS for c,m in d),'UNKNOWN_SUMMARY_ROW')
    for c in CO:
        for m in ALLMODELS:
            if c=='MIMIC' and m in ('M4','M5'):continue # A10 explicitly excludes these.
            req((c,m) in d,'MISSING_SUMMARY '+c+' '+m)
    for (c,m),r in d.items():
        if c not in CO:continue
        e,l,h=map(num,[r['E'],r['CI_low_95'],r['CI_high_95']]);req(l<=h,'CI_ORDER '+c+' '+m)
        if r['variance']!='NA':req(num(r['variance'])>=0,'VARIANCE '+c+' '+m)
        if m in MODELS and not(c=='MIMIC' and m in ('M4','M5')):req(num(r['variance'])>0,'POOL_VARIANCE '+c+' '+m)
    # Independent frozen aggregate provenance checks. No bootstrap or record-level data parsed.
    f=uniq(read(root,FOREST,'cohort E variance'),('cohort',))
    for c in THREE:
        p=d[c,'M3'];r=f[c,];req(close(p['E'],r['E'],1e-12) and close(p['variance'],r['variance'],1e-12),'M3_FOREST_DRIFT '+c)
        q=[r for r in read(root,ENDPOINT[c],'model metric point_estimate ci_low_95 ci_high_95') if r['model']=='M3' and r['metric']=='M3.E'];req(len(q)==1,'M3_ENDPOINT_ROW '+c)
        req(all(close(p[k],q[0][j],1e-12) for k,j in [('E','point_estimate'),('CI_low_95','ci_low_95'),('CI_high_95','ci_high_95')]),'M3_ENDPOINT_DRIFT '+c)
    v=uniq(read(root,VAR,'cohort model E variance ci_low_95 ci_high_95'),('cohort','model'))
    for c in THREE:
        for m in MODELS[1:]:
            req((c,m) in v,'SECONDARY_VARIANCE_MISSING '+c+' '+m);req(all(close(d[c,m][k],v[c,m][j],1e-12) for k,j in [('E','E'),('variance','variance'),('CI_low_95','ci_low_95'),('CI_high_95','ci_high_95')]),'SECONDARY_VARIANCE_DRIFT '+c+' '+m)
    h=uniq(read(root,H3,'model E_test V_test E_test_CI_low_95 E_test_CI_high_95'),('model',))
    for m in ('M1','M2','M3','M3-CPSC'):
        req((m,) in h,'MIMIC_H3_MISSING '+m);req(all(close(d['MIMIC',m][k],h[m,][j],1e-12) for k,j in [('E','E_test'),('variance','V_test'),('CI_low_95','E_test_CI_low_95'),('CI_high_95','E_test_CI_high_95')]),'MIMIC_H3_DRIFT '+m)
    return d

def fit(dl,d,m,cs):return dl([num(d[c,m]['E']) for c in cs],[num(d[c,m]['variance']) for c in cs])
NUMFIELDS=('k','pooled_E','ci_low_95','ci_high_95','tau2','I2_percent','Q','df_Q','prediction_low_95','prediction_high_95','prediction_df','fixed_effect_E','fixed_ci_low_95','fixed_ci_high_95')
def reproduce(root,d,dl):
    a=read(root,H2,' '.join(NUMFIELDS)+' h2_ci_excludes_zero');req(len(a)==1,'H2_ROW_COUNT')
    b=uniq(read(root,SECOND,'model cohorts '+' '.join(NUMFIELDS)+' weight_LSAS weight_SPH weight_GEORGIA'),('model',));req(set(b)=={(m,) for m in MODELS[1:]},'SECONDARY_POOLED_MODELS')
    rows=[]
    for m in MODELS:
        r=a[0] if m=='M3' else b[m,];x=fit(dl,d,m,THREE);fields=list(NUMFIELDS)
        if m=='M3':fields+=['h2_ci_excludes_zero']
        else:
            req(r['cohorts']=='LSAS;SPH;GEORGIA','SECONDARY_COHORT_ORDER');x.update({'weight_'+c:w for c,w in zip(THREE,x['weights_random'])});fields+=['weight_'+c for c in THREE]
        for k in fields:
            val=x[k];old=r[k];diff='NA'
            if isinstance(val,bool):ok=str(val).lower()==old.lower()
            else:diff=abs(num(old)-num(val));ok=diff<=1e-9
            rows.append(dict(model=m,field=k,frozen=old,recomputed=val,abs_difference=diff,tolerance=1e-9,result='PASS' if ok else 'FAIL',status='EXPLORATORY'))
    return rows

def pooling(d,dl):
    rows=[];het=[]
    for m in MODELS:
        base=CO if m in ('M3','M3-CPSC') else THREE
        sets=[('ALL',base)]+[('WITHOUT_'+c,tuple(x for x in base if x!=c)) for c in (base if len(base)==4 else ('LSAS',))]
        for name,cs in sets:
            x=fit(dl,d,m,cs);k=len(cs);reason='k=2: heterogeneity estimates not reportable under A10; DL pooling uses its internally computed tau2; prediction interval df=0' if k==2 else ''
            r=dict(model=m,analysis=name,cohorts=';'.join(cs),**{key:x[key] if x[key] is not None else 'NA' for key in NUMFIELDS},cohort_E=';'.join(c+':'+d[c,m]['E'] for c in cs),cohort_variance=';'.join(c+':'+d[c,m]['variance'] for c in cs),na_reason=reason,status='EXPLORATORY')
            if k==2:
                for key in ('tau2','I2_percent','Q'):r[key]='NA'
            rows.append(r)
            if name in ('ALL','WITHOUT_LSAS'):het.append({key:r[key] for key in ('model','analysis','cohorts','k','tau2','I2_percent','Q','df_Q','na_reason','status')})
    return rows,het

def cohort_table(root,d):
    rows=[]
    for c in CO:
        io_rows=read(root,IO[c],'model variant quantity metric point_estimate ci_low_95 ci_high_95')
        ios=uniq([r for r in io_rows if r['variant']=='intercept_only' and r['quantity']=='E'],('model',))
        req(all((m,) in ios for m in ('M1','M2','M3')),'INTERCEPT_E_MISSING '+c)
        for m in ALLMODELS:
            if c=='MIMIC' and m in ('M4','M5'):continue
            r=d[c,m];p=ios.get((m,));l,h=map(num,[r['CI_low_95'],r['CI_high_95']]);reason=''
            if p:
                req(p['metric']==m+'.IO.E','INTERCEPT_METRIC '+c+' '+m);e,il,ih=map(num,[p['point_estimate'],p['ci_low_95'],p['ci_high_95']]);req(il<=ih,'INTERCEPT_CI_ORDER');vals=[p['point_estimate'],p['ci_low_95'],p['ci_high_95'],str(il>0 or ih<0).upper()]
            else:vals=['NA']*4;reason='No frozen intercept-only E row for this model; no new fitting authorized'
            if r['variance']=='NA':reason=('; '.join(x for x in (reason,'Full variance not exported in frozen summary; no reconstruction') if x))
            rows.append(dict(cohort=c,model=m,E_full=r['E'],full_CI_low_95=r['CI_low_95'],full_CI_high_95=r['CI_high_95'],full_CI_excludes_zero=str(l>0 or h<0).upper(),full_variance=r['variance'],E_intercept_only=vals[0],intercept_CI_low_95=vals[1],intercept_CI_high_95=vals[2],intercept_CI_excludes_zero=vals[3],full_source=r['source'],intercept_source=IO[c] if p else 'NA',na_reason=reason,status='EXPLORATORY'))
    return rows

def analyze(root,dl):
    d=summary(root);rep=reproduce(root,d,dl)
    if any(r['result']=='FAIL' for r in rep):return {'reproduction_check.csv':csv_blob(rep)},None,rep
    ct=cohort_table(root,d);p,h=pooling(d,dl)
    return {'reproduction_check.csv':csv_blob(rep),'pooled_leave_one_out.csv':csv_blob(p),'cohort_table_full_vs_intercept_only.csv':csv_blob(ct),'heterogeneity_with_without_lsas.csv':csv_blob(h)},p,rep

def fmt(v):return str(v)
def markdown(rows,cols):return '| '+' | '.join(cols)+' |\n| '+' | '.join(['---']*len(cols))+' |\n'+''.join('| '+' | '.join(fmt(r[k]).replace('|','/').replace('\n',' ') for k in cols)+' |\n' for r in rows)
def decision(r):
    if r['ci_low_95']>0:return 'The exploratory pooled penalty is present outside LSAS; report its magnitude and interval.'
    if r['ci_high_95']>=0:return 'The positive pooled penalty depends on LSAS under the A10 decision rule; LSAS code semantics remain unverified. A CI including zero does not prove absence of an effect.'
    return 'The CI is entirely negative. A10 does not specify this outcome; report it as observed numerical output and request Director adjudication without a positive-penalty claim.'
def run(root,out,report):
    snap=preflight(root);out.mkdir();receipt={'status':'EXPLORATORY','task':'T14','input_and_code_hashes':dict(sorted(snap.items())),'scope':'Aggregate CSV parsing only; opaque SHA-256 verification of all manifest members. No new test access.'};new(out/'FREEZE_RECEIPT.json',(json.dumps(receipt,indent=2,sort_keys=True)+'\n').encode());fh=sha(out/'FREEZE_RECEIPT.json');log('T14_FREEZE_RECEIPT_SHA256',fh)
    from t09_pool import dl
    req(Path(sys.modules['t09_pool'].__file__).resolve()==safe(root,'src/t09_pool.py'),'IMPORT_PATH');req(Path(sys.modules['t09_common'].__file__).resolve()==safe(root,'src/t09_common.py'),'COMMON_IMPORT_PATH')
    subprocess.run([sys.executable,'-B',str(root/'tests/test_t14.py')],check=True,cwd=root);log('T14_SYNTHETIC_TESTS_PASS=YES')
    first,p,rep=analyze(root,dl)
    new(out/'reproduction_check.csv',first['reproduction_check.csv'])
    if p is None:
        bad=[r for r in rep if r['result']=='FAIL'];log('T14_REPRODUCTION_FAIL',json.dumps(bad));raise RuntimeError('REPRODUCTION_MISMATCH '+json.dumps(bad))
    log('T14_REPRODUCTION_PASS',len(rep),'tolerance=1e-9')
    for k,b in first.items():
        if k!='reproduction_check.csv':new(out/k,b)
    check(root,snap);second,p2,_=analyze(root,dl);req(first==second and all((out/k).read_bytes()==b for k,b in second.items()),'SECOND_RUN_NOT_IDENTICAL');log('T14_SECOND_RUN_BYTE_IDENTICAL=YES')
    check(root,snap);req(sha(out/'FREEZE_RECEIPT.json')==fh,'FREEZE_DRIFT');m=out/'MANIFEST.sha256';new(m,''.join(f'{sha(q)}  {q.name}\n' for q in sorted(out.iterdir()) if q.is_file()).encode());mh=sha(m);r=next(x for x in p if x['model']=='M3' and x['analysis']=='WITHOUT_LSAS');status=f'T14_PASS M3_WITHOUT_LSAS_E={r["pooled_E"]!r} CI95=[{r["ci_low_95"]!r},{r["ci_high_95"]!r}]'
    ct=list(csv.DictReader(first['cohort_table_full_vs_intercept_only.csv'].decode().splitlines()));na_io=sum(x['E_intercept_only']=='NA' for x in ct);na_var=sum(x['full_variance']=='NA' for x in ct)
    txt='# NCHU_5090_A03-T14 | A10 sensitivity\n\n**EXPLORATORY (post hoc).** Frozen aggregate outputs only. No waveform, scoring, model, threshold or split changes. All prior manifest members verified as opaque bytes; no record-level score or split file parsed.\n\n'+f'Freeze receipt SHA-256: `{fh}`\n\nManifest SHA-256: `{mh}`\n\nReproduction: {len(rep)}/{len(rep)} fields PASS at absolute tolerance 1e-9. Two independent aggregate analysis passes yielded byte-identical CSVs.\n\nPooling sets: {len(p)}; cohort-table rows: {len(ct)}; missing frozen intercept-only rows: {na_io}; missing full variances (descriptive M1/M2): {na_var}. Heterogeneity rows: 8. Prior manifest members verified: {len(snap)-len(SOURCE_PINS)-4-len(PINS)}.\n\n'+markdown(p,['model','analysis','cohorts','k','pooled_E','ci_low_95','ci_high_95','fixed_effect_E','tau2','I2_percent','Q','prediction_low_95','prediction_high_95'])+'\n'+decision(r)+'\n\n## Full versus intercept-only (frozen aggregate endpoints)\n\n'+markdown(ct,['cohort','model','E_full','full_CI_low_95','full_CI_high_95','full_CI_excludes_zero','E_intercept_only','intercept_CI_low_95','intercept_CI_high_95','intercept_CI_excludes_zero'])+'\nThe frozen T09 DL routine supplies normal random-effect CIs, fixed-effect estimates and t prediction intervals (k-2 df). No Hartung-Knapp calculation was added. At k=2, DL is used internally unchanged but tau2, I2 and Q are suppressed per A10; this does not mean the mathematical Q is undefined. Prediction interval is NA at k=2. M4/M5 MIMIC excluded by A10 even if present in summary. Cohort table includes M1/M2 as existing descriptive endpoints, with no pooling. Missing frozen intercept-only E is NA, no new fitting.\n\nPath B does not verify the clinical meaning of code 164890007, and no claim is upgraded to OBSERVED.\n\n'+status+'\n';new(report,txt.encode());log('T14_MANIFEST_SHA256',mh);log(status)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--project-root',required=True);a=ap.parse_args();root=Path(a.project_root).resolve();out=root/'outputs/T14';report=root/'reports/NCHU_5090_A03-T14_REPORT.md'
    if root.name!=CONFIG['project'] or out.exists() or report.exists() or any(p.resolve()!=p.absolute() or not p.is_dir() for p in (out.parent,report.parent)):
        log('T14_FAIL OUTPUT_EXISTS_OR_UNSAFE_ROOT M3_WITHOUT_LSAS_E=NA CI95=NA');sys.exit(2)
    try:run(root,out,report)
    except Exception as e:
        traceback.print_exc();status='T14_FAIL M3_WITHOUT_LSAS_E=NA CI95=NA';msg=f'# T14 failure report\n\nEXPLORATORY. Execution stopped; no new scoring or waveform access.\n\nFailure: {e}\n\n{status}\n';
        if not report.exists():new(report,msg.encode())
        log(status);sys.exit(2)
