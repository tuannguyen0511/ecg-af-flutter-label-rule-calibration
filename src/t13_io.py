"""Input gates, canonical signal adapter. No reader/private paths."""
import ast,csv,hashlib,inspect,re,copy,importlib
from pathlib import Path
from collections import Counter
import numpy as np
from t13_features import LEADS,filled,FeatureFail
PINS={'src/t04_signal.py':'1d6d17887919ed9454790fd85e5fccd2ce2134c660826a15668b120360f1c624','src/t04_common.py':'386b1b9a94eabc35a3f96f8876afa19e5a6c51a7e67e4202c116f36db6985a63','src/t10c_stage.py':'67bcedb4bc7917df031cdd9453819dc86e77c9796499edd62dfff2ff1830f5a4'}
PTB='PTB-XL_v1.0.3/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3'
LSAS='LSAS-ECG_ecg-arrhythmia_v1.0.0'
RID=re.compile(r'a-large-scale-12-lead-electrocardiogram-database-for-arrhythmia-study-1\.0\.0/WFDBRecords/(\d{2})/\d{3}/JS\d+\Z')
PTB_RID=re.compile(r'records500/\d+/\d+_hr\Z')
GROUPS={'AF':882,'G2':222,'G3a':5825,'G3b':1630,'NEITHER':3791}
class GateError(RuntimeError):pass

def req(v,msg):
    if not v: raise GateError(msg)
def log(*a):print(*a,flush=True)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def safe(base,rel):
    p=base/rel
    req(not Path(rel).is_absolute() and '..' not in Path(rel).parts and p.is_relative_to(base) and p.resolve()==p.absolute(),'UNSAFE_PATH')
    return p

def rows(p,cols):
    with p.open(encoding='utf-8-sig',newline='') as f:
        r=csv.reader(f);h=next(r);req(len(h)==len(set(h)) and set(cols)<=set(h),'MISSING_COLUMNS '+p.name)
        ix=[h.index(c) for c in cols]; out=[]
        for z in r:
            req(len(z)==len(h),'CSV_ROW '+p.name);out.append(dict(zip(cols,(z[i] for i in ix))))
    log('T13_INPUT',p.name,'N='+str(len(out)),'SELECTED_COLUMNS='+','.join(cols));return out

def uniq(rs,key):
    d={r[key]:r for r in rs};req(len(d)==len(rs) and '' not in d,'DUPLICATE_OR_EMPTY_ID');return d

def verify_members(folder,pin,names):
    p=safe(folder,'MANIFEST.sha256');req(sha(p)==pin,'MANIFEST_PIN '+folder.name);snap={p:pin};found=set()
    for l in p.read_text(encoding='utf-8-sig').splitlines():
        m=re.fullmatch(r'([a-fA-F0-9]{64})\s+\*?(.+)',l);req(m is not None,'MANIFEST_FORMAT')
        n=m[2].replace('\\','/');req(n not in found,'MANIFEST_DUPLICATE');found.add(n)
        if n in names:
            q=safe(folder,n);req(q.is_file() and sha(q)==m[1].lower(),'MANIFEST_MEMBER '+n);snap[q]=m[1].lower()
    req(set(names)<=found,'MANIFEST_REQUIRED_MEMBERS');return snap

def ptb_scope(root,raw,snap):
    snap.update(verify_members(root/'outputs/T03','e822ef4277bc437b63f180704cb6f05502b8f290d6b3847b83872b2502bc0706',{'ptbxl_labels.csv'}))
    meta=safe(raw,PTB+'/ptbxl_database.csv');snap[meta]=sha(meta)
    def norm(rs):
        for r in rs:
            r['ecg_id']=str(int(r['ecg_id']));pat=float(r['patient_id']);req(np.isfinite(pat) and pat.is_integer(),'PATIENT_ID');r['patient_id']=str(int(pat))
        return uniq(rs,'ecg_id')
    db=norm(rows(meta,['ecg_id','patient_id','strat_fold','filename_hr','scp_codes']))
    frozen=norm(rows(root/'outputs/T03/ptbxl_labels.csv',['ecg_id','patient_id','strat_fold','filename_hr']))
    req(len(db)==len(frozen)==21799 and set(db)==set(frozen),'PTB_METADATA_COUNT')
    allow={};forbid=set();both=0;patientfold={}
    for rid,r in db.items():
        old=frozen[rid];f=int(r['strat_fold']);req(1<=f<=10 and f==int(old['strat_fold']),'PTB_FOLD_DRIFT')
        req(int(r['patient_id'])==int(old['patient_id']) and r['filename_hr'].replace('\\','/')==old['filename_hr'].replace('\\','/'),'PTB_JOIN_DRIFT')
        pat=str(int(r['patient_id']));req(patientfold.setdefault(pat,f)==f,'PTB_PATIENT_CROSS_FOLD')
        if f==10:forbid.add(rid);continue  # never parse test diagnoses or access raw paths
        codes=ast.literal_eval(r['scp_codes']);req(isinstance(codes,dict),'SCP_CODES')
        af='AFIB' in codes;afl='AFLT' in codes
        if af and afl:both+=1;continue
        if not(af or afl):continue
        rel=r['filename_hr'].replace('\\','/');req(PTB_RID.fullmatch(rel) and int(Path(rel).name.split('_')[0])==int(rid),'PTB_PATH_ID')
        allow[rid]=dict(record_id=rid,patient_id=pat,fold=f,y=int(afl),rel=rel)
    counts=Counter(r['y'] for r in allow.values());req(counts=={0:1347,1:51} and both==15,'PTB_DIRECTOR_COUNTS '+str((counts,both)))
    req(not(set(allow)&forbid),'PTB_TEST_OVERLAP');log('T13_PTB_SCOPE AF=1347 AFL=51 BOTH_EXCLUDED=15 FOLD10_FORBIDDEN='+str(len(forbid)))
    return meta.parent,allow,forbid

def lsas_scope(root,raw,snap,group_for):
    f=root/'outputs/T04';names={'scores_lsas_calibration.csv','scores_lsas_audit.csv','a4_split_manifest.csv'}
    snap.update(verify_members(f,'0df8f107f572e215fc89e52f49865166d1009deb1ba223c19e80bb92ebe87edb',names))
    c=['record_id','batch_1','category_v2']; cal=uniq(rows(f/'scores_lsas_calibration.csv',c),'record_id');audit=uniq(rows(f/'scores_lsas_audit.csv',c),'record_id');ss=uniq(rows(f/'a4_split_manifest.csv',c+['split_a4','set_type']),'record_id')
    forbid={rid for rid,r in ss.items() if r['split_a4']=='test'}
    req((len(cal),len(audit),len(ss),len(forbid))==(4895,33089,42879,4895),'LSAS_INPUT_COUNTS');req(not(set(cal)&set(audit)) and not((set(cal)|set(audit))&forbid),'LSAS_TEST_OVERLAP')
    allow={}
    for role,d in [('calibration',cal),('audit',audit)]:
        for rid,r in d.items():
            req(rid in ss,'LSAS_JOIN_MISSING');m=ss[rid];match=RID.fullmatch(rid)
            req(match and int(match[1])==int(r['batch_1'])==int(m['batch_1']) and r['category_v2']==m['category_v2'],'LSAS_METADATA_DRIFT')
            req(m['split_a4']=='calibration' if role=='calibration' else m['split_a4'] not in ('test','calibration') and m['set_type']!='a4_primary','LSAS_ROLE_DRIFT')
            g=group_for(r,role)
            if g:allow[rid]=dict(record_id=rid,group=g,batch=f"{int(r['batch_1']):02d}",rel=rid)
    counts=Counter(r['group'] for r in allow.values());req(counts==GROUPS,'LSAS_POOL_DRIFT '+str(counts));log('T13_LSAS_SCOPE',dict(counts),'TEST_FORBIDDEN=4895')
    return safe(raw,LSAS),allow,forbid

class Scope:
    def __init__(self,base,allow,forbid,extension):
        self.base=base;self.allow=allow;self.forbid=forbid;self.ext=extension;self.denied=0;self.reads=0
        req(not(set(allow)&set(forbid)),'ALLOWLIST_OVERLAP')
    def guard(self,rid):
        if rid not in self.allow or rid in self.forbid:
            self.denied+=1;raise GateError('FORBIDDEN_ID_BEFORE_RAW_ACCESS')
        return safe(self.base,self.allow[rid]['rel'])
    def preflight_paths(self):
        # Record-level absence is a FEATURE_FAIL, not an unauthorized read.
        req(self.base.is_dir() and self.base.resolve()==self.base.absolute(),'RAW_ROOT')
        for rid in self.allow:
            p=self.guard(rid)
            for ext in ('.hea',self.ext):safe(self.base,p.with_suffix(ext).relative_to(self.base))
    def load(self,rid,adapter):
        p=self.guard(rid);self.reads+=1
        return adapter.load(p,self.ext)

class PhysicalAdapter:
    """Use pinned T04 loader, with a scoped in-memory physical-record adapter.
    Raw read is guarded by caller. Fill raw physical values before legacy loader
    to avoid legacy nonfinite rejection; independently check canonical output.
    """
    def __init__(self,mod,wfdb):
        self.mod=mod;self.wfdb=wfdb;self.loader=mod.load_physical
        sig=inspect.signature(self.loader);self.sig=sig;first=next(iter(sig.parameters.values()),None);self.path_type=str if first and first.annotation in (str,'str') else Path
        # Accept the one-record-path API, or a required named wfdb dependency.
        self.kw={}
        try:sig.bind(Path('probe'))
        except TypeError:
            for name in ('wfdb','wfdb_module'):
                if name in sig.parameters:
                    try:sig.bind(Path('probe'),**{name:wfdb});self.kw={name:wfdb};break
                    except TypeError:pass
            else:raise GateError('LOAD_PHYSICAL_UNSUPPORTED_SIGNATURE '+str(sig))
        src=inspect.getsource(mod.rr_features).lower();req('xqrs' in src,'RR_QRS_RULE_NOT_FOUND')
        log('T13_T04_ADAPTER_SIGNATURE',str(sig),'RR_RULE_SOURCE_PINNED=YES')
    def load(self,p,ext):
        try:
            if not p.with_suffix('.hea').is_file() or not p.with_suffix(ext).is_file():raise FeatureFail('RAW_FILE_MISSING')
            h=self.wfdb.rdheader(str(p))
            if h.fs!=500 or h.sig_len!=5000 or h.n_sig!=12:raise FeatureFail('HEADER_GEOMETRY')
            if not h.file_name or any(n!=p.name+ext for n in h.file_name):raise FeatureFail('HEADER_FILE_SCOPE')
            r=self.wfdb.rdrecord(str(p),physical=True)
        except FeatureFail:raise
        except Exception as e:raise FeatureFail('RAW_READ_'+type(e).__name__) from e
        if getattr(r,'fs',500)!=500 or getattr(r,'sig_len',5000)!=5000 or getattr(r,'n_sig',12)!=12:raise FeatureFail('RECORD_GEOMETRY')
        names=[str(n).strip().upper() for n in r.sig_name];want=[n.upper() for n in LEADS]
        if len(names)!=12 or set(names)!=set(want):raise FeatureFail('LEAD_ORDER')
        ix=[names.index(n) for n in want];units=[str(r.units[j]).strip().lower().replace('μ','u').replace('µ','u') for j in ix];factor={'mv':1.,'uv':.001,'v':1000.}
        if not all(u in factor for u in units):raise FeatureFail('UNIT')
        a=np.asarray(r.p_signal,dtype=np.float64)
        if a.shape!=(5000,12):raise FeatureFail('SHAPE')
        fac=np.asarray([factor[u] for u in units]);expected,counts=filled(a[:,ix]*fac)
        rcopy=copy.copy(r);rawcopy=a.copy();rawcopy[:,ix]=expected/fac;rcopy.p_signal=rawcopy
        rd=self.wfdb.rdrecord;rh=self.wfdb.rdheader;calls=[0]
        def match(q):req(Path(q).resolve()==p.resolve(),'LOADER_RAW_SCOPE_VIOLATION')
        def rdproxy(q,*args,**kw):
            match(q);req(kw.get('physical',True) is not False and not args and set(kw)<= {'physical','return_res'} and kw.get('return_res',64) in (32,64),'LOADER_READ_OPTIONS_UNSUPPORTED');calls[0]+=1;return copy.deepcopy(rcopy)
        def rhproxy(q,*args,**kw):match(q);return copy.deepcopy(h)
        # Also support a direct imported alias of rdrecord/rdheader.
        aliases={k:v for k,v in vars(self.mod).items() if v is rd or v is rh}
        try:
            self.wfdb.rdrecord=rdproxy;self.wfdb.rdheader=rhproxy
            for k,v in aliases.items():setattr(self.mod,k,rdproxy if v is rd else rhproxy)
            z=self.loader(self.path_type(p),**self.kw)
        except GateError:raise
        except Exception as e:
            if not np.isfinite(expected).all():raise FeatureFail('LOADER_REJECTED_ALL_NONFINITE_UNUSED_LEAD') from e
            raise GateError('T04_LOADER_INCOMPATIBLE '+type(e).__name__+': '+str(e)) from e
        finally:
            self.wfdb.rdrecord=rd;self.wfdb.rdheader=rh
            for k,v in aliases.items():setattr(self.mod,k,v)
        req(calls[0]>=1,'T04_LOADER_DID_NOT_USE_SCOPED_WFDB')
        choices=z if isinstance(z,(tuple,list)) else (z,);arrays=[]
        for v in choices:
            if isinstance(v,np.ndarray) and v.shape in ((5000,12),(12,5000)):
                arrays.append(v if v.shape==(5000,12) else v.T)
        req(len(arrays)==1,'T04_LOADER_RETURN_SCHEMA');aout=np.asarray(arrays[0],dtype=np.float64)
        req(np.allclose(aout,expected,rtol=2e-6,atol=2e-7,equal_nan=True),'T04_LOADER_CANONICAL_MISMATCH')
        return aout,counts
