"""T10A synthetic-only simulation. No project data access."""
import argparse,csv,hashlib,itertools,json,math,os,sys,time,tempfile,platform,shutil
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
GRID=((3,5),(.25,.5,.75),(.04,.18),(.003,.01,.02,.045),(1000,5000))
FIELDS=['DELTA','POS','pi_AF','pi_AFL','n','replicate','E','P_model','P_null','info','misfit','E_cf','SE_cf','covered','status','failure_reason','lbfgs_fits','irls_fits','failed_fits']
CONFIG={'DELTA':[3,5],'POS':[.25,.5,.75],'pi_AF':[.04,.18],'pi_AFL':[.003,.01,.02,.045],'n':[1000,5000],'replicates':200,'seed':20261129,'folds':5,'interval_multiplier':1.96,'sigma':1,'penalty':None,'solver':'lbfgs','max_iter':1000,'tol':1e-10,'N1':{'gradient_max':1e-8,'irls_max_iter':100,'max_failed_fraction':0.01}}
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def draw(rng,d,p,a,f,n):
    na,nf=round(n*a),round(n*f); nn=n-na-nf
    s=np.concatenate([rng.normal(0,1,nn),rng.normal(d,1,na),rng.normal(p*d,1,nf)])
    y=np.repeat([0,1,2],[nn,na,nf]); return s,y

class FitFailed(RuntimeError): pass

def fit(s,y,audit=None):
    """N1 reusable fit: training-only scaling; gradient in standardized coordinates."""
    s=np.asarray(s,dtype=float);y=np.asarray(y,dtype=float)
    mu=float(s.mean());sd=float(s.std(ddof=0));n=len(y)
    def fail(reason):
        if audit is not None: audit['failed_fits']+=1
        raise FitFailed(reason)
    if not np.isfinite(s).all() or not np.isfinite(sd) or sd<=0 or len(np.unique(y))!=2: fail('INVALID_TRAINING_INPUT')
    z=(s-mu)/sd; X=np.column_stack((np.ones(n),z))
    def grad(t):return X.T@(expit(X@t)-y)/n
    def valid(t):return np.isfinite(t).all() and np.max(np.abs(grad(t)))<1e-8
    def objective(t):
        u=X@t;return float(np.mean(np.logaddexp(0,u)-y*u))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always',ConvergenceWarning);warnings.simplefilter('ignore',FutureWarning)
        try:m=LogisticRegression(penalty=None,solver='lbfgs',max_iter=1000,tol=1e-10).fit(z[:,None],y)
        except (ValueError,FloatingPointError,OverflowError) as exc:fail('LBFGS_NO_SOLUTION_'+type(exc).__name__)
    t=np.array([m.intercept_[0],m.coef_[0,0]],dtype=float)
    if not any(issubclass(v.category,ConvergenceWarning) for v in w) and valid(t):
        solver='lbfgs_fits'
    else:
        solver='irls_fits'
        for _ in range(100):
            if valid(t):break
            if not np.isfinite(t).all():fail('IRLS_NONFINITE_START')
            prob=expit(X@t);weight=prob*(1-prob);H=(X.T*weight)@X/n;g=grad(t)
            try:step=np.linalg.solve(H,g)
            except np.linalg.LinAlgError:fail('IRLS_SINGULAR_HESSIAN')
            old=objective(t);scale=1.
            for _ in range(60):
                candidate=t-scale*step
                if np.isfinite(candidate).all() and (objective(candidate)<=old+1e-15 or valid(candidate)):break
                scale*=.5
            else:fail('IRLS_LINE_SEARCH')
            t=candidate
        if not valid(t):fail('IRLS_GRADIENT_NOT_MET')
    if audit is not None:audit[solver]+=1
    b=float(t[1]/sd);a=float(t[0]-t[1]*mu/sd)
    if not np.isfinite([a,b]).all():fail('BACKTRANSFORM_NONFINITE')
    return a,b
def endpoint(cal,test,audit=None):
    s,c=cal;t,z=test; a=c==1;l=c!=0; y=z!=0
    aa,ab=fit(s,a,audit);la,lb=fit(s,l,audit)
    qa=expit(aa+ab*t);ql=expit(la+lb*t)
    pm=float(np.mean((qa-y)**2)-np.mean((ql-y)**2));pn=float(np.mean((a.mean()-y)**2)-np.mean((l.mean()-y)**2))
    e=pm-pn;g=ql-qa;info=float(np.mean(g*g)-pn);mis=float(2*np.mean(g*(y-ql)))
    require(np.isfinite([e,pm,pn,info,mis]).all() and abs(e-info-mis)<1e-12,'IDENTITY_FAIL')
    return e,pm,pn,info,mis

def folds(y,rng):
    # Stratify by y_ALL only, distributing each class as evenly as possible.
    parts=[np.array_split(rng.permutation(np.flatnonzero(mask)),5) for mask in (y==0,y!=0)]
    return [np.sort(np.concatenate([p[k] for p in parts])) for k in range(5)]
def crossfit(cal,rng,audit=None,partition=None):
    s,y=cal; vals=[];allidx=np.arange(len(y))
    for ix in (folds(y,rng) if partition is None else partition):
        tr=np.setdiff1d(allidx,ix,assume_unique=True)
        vals.append(endpoint((s[tr],y[tr]),(s[ix],y[ix]),audit)[0])
    return float(np.mean(vals)),float(np.std(vals,ddof=1)/math.sqrt(5))
def replicate(rng,cell):
    cal=draw(rng,*cell);test=draw(rng,*cell)
    # Consume fold RNG even when the full calibration fit fails.
    partition=folds(cal[1],rng);audit=dict(lbfgs_fits=0,irls_fits=0,failed_fits=0)
    try:
        e,pm,pn,i,m=endpoint(cal,test,audit);cf,se=crossfit(cal,rng,audit,partition)
        return e,pm,pn,i,m,cf,se,int(abs(cf-e)<=1.96*se),'VALID','',*audit.values()
    except FitFailed as exc:
        return *(['NA']*8),'FIT_FAILED',str(exc),*audit.values()
def csvout(path,fields,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(fields);w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def simulate(out,grid=GRID,reps=200,seed=20261129,figures=True):
    out.mkdir(parents=True,exist_ok=False);rng=np.random.default_rng(seed);rows=[];summary=[];cells=list(itertools.product(*grid))
    sf=FIELDS[:5]+[f'{m}_{q}' for m in ('E','info','misfit','P_null') for q in ('mean','p2_5','p97_5')]+['bias','RMSE','coverage','valid_replicates','failed_replicates','lbfgs_fits','irls_fits','failed_fits']
    for k,cell in enumerate(cells,1):
        rr=[]
        for j in range(1,reps+1):
            r=replicate(rng,cell);rr.append(r);rows.append((*cell,j,*r))
            if r[8]=='FIT_FAILED':print(f'T10A_FIT_FAILED cell={k} replicate={j} reason={r[9]}',flush=True)
        good=[r[:8] for r in rr if r[8]=='VALID'];failed=reps-len(good);stats=[]
        if good:
            x=np.asarray(good,dtype=float)
            for col in (0,3,4,2):stats.extend([float(x[:,col].mean()),*np.percentile(x[:,col],[2.5,97.5],method='linear')])
            err=x[:,5]-x[:,0];stats.extend([float(err.mean()),float(np.sqrt(np.mean(err**2))),float(x[:,7].mean())])
        else:stats=['NA']*15
        counts=[sum(r[i] for r in rr) for i in (10,11,12)]
        summary.append((*cell,*stats,len(good),failed,*counts))
        csvout(out/'sim_replicates.csv',FIELDS,rows);csvout(out/'sim_summary.csv',sf,summary)
        print(f'T10A_CELL={k}/{len(cells)} REPLICATES={k*reps} FAILED={failed} LBFGS={counts[0]} IRLS={counts[1]} FAILED_FITS={counts[2]}',flush=True)
        require(failed/reps<=.01,f'DIRECTOR_HANDOFF_CELL_{k}_FIT_FAILURE_RATE_EXCEEDS_1_PERCENT')
    if figures:
        selected=[r for r in summary if r[4]==5000 and r[2]==.04]; scatter=[(r[0],r[1],r[2],r[3],r[4],r[5],r[6],r[11]) for r in rows if r[4]==5000 and r[14]=='VALID']
        csvout(out/'fig_sim_E_vs_piAFL.csv',sf,selected);csvout(out/'fig_sim_crossfit.csv',FIELDS[:6]+['E','E_cf'],scatter)
        fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
        for ax,d in zip(axes,(3,5)):
            for p in (.25,.5,.75):
                z=sorted([r for r in selected if r[0]==d and r[1]==p],key=lambda r:r[3]);ax.plot([r[3] for r in z],[r[5] for r in z],marker='o',label=f'POS={p}')
            ax.set(title=f'DELTA={d}',xlabel='AFL prevalence');ax.legend();ax.axhline(0,color='gray',lw=.6)
        axes[0].set_ylabel('Mean E');fig.tight_layout();fig.savefig(out/'fig_sim_E_vs_piAFL.png',dpi=200,metadata={'Software':None});plt.close(fig)
        fig,ax=plt.subplots(figsize=(6,6));x=[r[6] for r in scatter];y=[r[7] for r in scatter];require(len(x)>0,'EMPTY_SCATTER');lo=min(x+y);hi=max(x+y);ax.scatter(x,y,s=5,alpha=.25);ax.plot([lo,hi],[lo,hi],color='black',lw=1);ax.set(xlabel='Test E',ylabel='Cross-fitted E');fig.tight_layout();fig.savefig(out/'fig_sim_crossfit.png',dpi=200,metadata={'Software':None});plt.close(fig)
    manifest=''.join(f'{sha(p)}  {p.name}\n' for p in sorted(out.iterdir()));(out/'MANIFEST.sha256').write_bytes(manifest.encode());return len(rows)
def peak_ram():
    if os.name=='nt':
        import ctypes
        from ctypes import wintypes
        class PMC(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(k,ctypes.c_size_t) for k in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
        p=PMC();p.cb=ctypes.sizeof(p);ctypes.windll.kernel32.GetCurrentProcess.restype=wintypes.HANDLE
        ok=ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(),ctypes.byref(p),p.cb);require(ok,'RAM_QUERY_FAIL');return int(p.PeakWorkingSetSize)
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
def compare(a,b):
    require({p.name:sha(p) for p in a.iterdir()}=={p.name:sha(p) for p in b.iterdir()},'DETERMINISM_FAIL')
def main(root):
    root=Path(root).resolve();require(root.name=='NCHU_5090_A03','PROJECT_MISMATCH');require(json.loads((root/'configs/t10a.yaml').read_text())==CONFIG,'CONFIG_MISMATCH')
    out=root/'outputs/T10A';report=root/'reports/NCHU_5090_A03-T10A_REPORT.md';require(not report.exists() and (not out.exists() or all(p.name=='_superseded_hf1' for p in out.iterdir())),'T10A_OUTPUT_ALREADY_EXISTS')
    print('T10A_PREFLIGHT_PASS SYNTHETIC_ONLY=YES RAW_ACCESS=NO',flush=True);start=time.perf_counter()
    out.parent.mkdir(exist_ok=True);report.parent.mkdir(exist_ok=True)
    # Scratch directories are within the authorized output path; never read earlier project data.
    out.mkdir(exist_ok=True);a=out/'run_a';b=out/'run_b'
    try:
        n=simulate(a);require(n==19200,'ROW_COUNT');simulate(b);compare(a,b);print('T10A_FULL_DETERMINISM_PASS=YES',flush=True)
        for p in sorted(a.iterdir()):p.rename(out/p.name)
        a.rmdir();shutil.rmtree(b)
        elapsed=time.perf_counter()-start;ram=peak_ram();manifest=sha(out/'MANIFEST.sha256')
        text=f'# T10A executor report\n\nSTATUS: T10A_PASS\n\nSynthetic only; raw access NO.\nGrid: {json.dumps(CONFIG,sort_keys=True)}\nCells: 96; replicates: {n}; two full runs byte-identical.\nRuntime_s: {elapsed:.3f}\nPeak_RAM_bytes: {ram}\nN1: standardized fit, gradient gate, IRLS fallback; counts in sim_summary.csv. Failed replicates explicitly retained; summaries use valid replicates only. Archived HF1 files excluded from canonical manifest.\nPython: {platform.python_version()}\nManifest SHA256: {manifest}\n\n'+(out/'MANIFEST.sha256').read_text()
        with report.open('x',encoding='utf-8') as f:f.write(text)
        print(f'T10A_MANIFEST_SHA256={manifest}\nT10A_RUNTIME_S={elapsed:.3f} PEAK_RAM_BYTES={ram}\nT10A_PASS',flush=True)
    except BaseException as exc:
        if not report.exists():
            with report.open('x',encoding='utf-8') as f:f.write(f'# T10A executor report\n\nSTATUS: T10A_FAIL\nReason: {type(exc).__name__}: {exc}\nPartial output preserved.\n')
        print('T10A_FAIL PARTIAL_OUTPUT_PRESERVED=YES',flush=True);raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',required=True);main(p.parse_args().project_root)
