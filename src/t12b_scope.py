"""Exclusive authorized opening. No MIMIC raw path or waveform reader."""
import re
from t12a_guard import new_file,sha,digest,utc,safe
from t12b_analysis import req,COHORTS

def refuse(out,report):
    req(not out.exists() and not report.exists(),'OUTPUT_OR_OPEN_RECEIPT_EXISTS_STOP')

def freeze(out,report,snapshot,tests):
    refuse(out,report);out.mkdir(exist_ok=False);lines=[]
    for co in COHORTS:
        p=out/(co.lower()+'_test_ids.txt');b=('\n'.join(sorted(tests[co]))+'\n').encode();new_file(p,b);lines.append(f'{digest(b)}  outputs/T12B/{p.name}\n')
    b=('UTC='+utc()+'\nAUTHORIZATION=SECONDARY_LSAS_SPH_GEORGIA_ONLY\nTEST_OPENED=NO\n'+''.join(f'{h}  {p}\n' for p,h in sorted(snapshot.items()))+''.join(lines)).encode();p=out/'FREEZE_RECEIPT.txt';new_file(p,b);req(p.read_bytes()==b,'FREEZE_READBACK');return sha(p)

def open_once(out,fh):
    req(sha(out/'FREEZE_RECEIPT.txt')==fh and not list(out.glob('scores_*test*.csv')),'FREEZE_OR_SCORE_EXISTS')
    rec=(out/'FREEZE_RECEIPT.txt').read_text(encoding='utf-8')
    for co in COHORTS:
        p=out/(co.lower()+'_test_ids.txt');req(f'{sha(p)}  outputs/T12B/{p.name}\n' in rec,'TEST_ID_LIST_DRIFT '+co)
    new_file(out/'TEST_OPENED.flag',('UTC='+utc()+'\nCOHORTS=LSAS,SPH,GEORGIA\nMODELS=M4,M5,M3-CPSC\nMIMIC_WAVEFORM_ACCESS=NO\nFREEZE_RECEIPT_SHA256='+fh+'\nREOPEN_FORBIDDEN=YES\n').encode())

class Scope:
    def __init__(self,raw,tests,forbidden,flag,t08):self.raw=raw;self.tests=tests;self.forbidden=forbidden;self.flag=flag;self.t08=t08;self.seen=set()
    def path(self,co,r):
        req(co in COHORTS,'COHORT_NOT_AUTHORIZED');rid=r['record_id'];req(rid in self.tests[co] and r==self.tests[co][rid] and r['split']=='test' and rid not in self.forbidden[co],'ID_NOT_AUTHORIZED')
        if co=='LSAS':
            req(re.fullmatch(r'a-large-scale-12-lead-electrocardiogram-database-for-arrhythmia-study-1\.0\.0/WFDBRecords/\d{2}/\d{3}/JS\d+',rid),'LSAS_PATH_ID');base=self.raw/'LSAS-ECG_ecg-arrhythmia_v1.0.0';p=safe(base,rid);exts=('.hea','.mat')
        elif co=='SPH':
            req(re.fullmatch(r'A\d{5}',rid),'SPH_PATH_ID');base=self.raw/'SPH_figshare_5779802_v1/extracted_records';p=safe(base,rid);exts=('.h5',)
        else:
            base=self.raw/'CinC2021_v1.0.3/training/georgia';p=self.t08.georgia_stem(self.raw,r);exts=('.hea','.mat')
        req(base.resolve()==base.absolute() and p.resolve()==p.absolute() and p.is_relative_to(base),'RAW_PATH_ALIAS')
        for e in exts:
            q=p.with_suffix(e);req(q.is_file() and q.resolve()==q.absolute(),'RAW_FILE '+str(q))
        return p
    def read(self,co,r):
        p=self.path(co,r);rid=r['record_id'];req(self.flag.is_file() and (co,rid) not in self.seen,'NOT_OPEN_OR_ALREADY_READ');self.seen.add((co,rid))
        import wfdb
        from t11c_io import physical
        # T08's internal scope uses a calibration alias; actual locked test role never changes.
        alias=dict(r,split='calibration');allowed=set(self.tests[co]);forbidden=self.forbidden[co]
        if co=='GEORGIA':
            h=wfdb.rdheader(str(p));req(h.file_name and all(z==p.name+'.mat' for z in h.file_name),'GEORGIA_HEADER_PATH')
        return physical(self.raw,alias,co,self.t08,allowed,forbidden)
