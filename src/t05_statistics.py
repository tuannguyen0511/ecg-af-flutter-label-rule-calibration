"""Approved A5 endpoint definitions and paired bootstrap, independent of waveform access."""
from __future__ import annotations
import warnings,math
from dataclasses import dataclass
import numpy as np
from scipy.special import expit
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.exceptions import ConvergenceWarning

MODELS=('M1','M2','M3')
CELLS={'C1':('AF','AF'),'C2':('AF','ALL'),'C3':('ALL','ALL'),'C4':('ALL','AF')}
BETWEEN_CELLS=('C1','C2','C3')
SEXES=('Male','Female')

@dataclass
class Frame:
    ids:np.ndarray
    y:dict
    s:dict
    raw_prob:dict
    category:np.ndarray
    sex:np.ndarray
    def __len__(self):return len(self.ids)
    def take(self,ix):
        return Frame(self.ids[ix],{k:v[ix] for k,v in self.y.items()},
                     {k:v[ix] for k,v in self.s.items()},
                     {k:v[ix] for k,v in self.raw_prob.items()},self.category[ix],self.sex[ix])

class InvalidResample(Exception):pass

def create_frame(manifest,score):
    ids=sorted(score)
    if set(manifest)!=set(ids):raise RuntimeError('T05_SCORE_MANIFEST_SET_MISMATCH')
    y={'AF':np.array([int(manifest[r]['af_rule_AF']) for r in ids],dtype=np.int8),
       'ALL':np.array([int(manifest[r]['af_rule_AFAFL']) for r in ids],dtype=np.int8)}
    if np.any(y['AF']>y['ALL']):raise RuntimeError('T05_AF_MUST_BE_SUBSET_OF_ALL')
    s={k:np.array([float(score[r][f'{k}_AF_logit']) for r in ids],dtype=np.float64) for k in MODELS}
    p={k:np.array([float(score[r][f'{k}_AF_probability']) for r in ids],dtype=np.float64) for k in MODELS}
    for k in MODELS:
        if not np.isfinite(s[k]).all() or not np.isfinite(p[k]).all() or np.any((p[k]<0)|(p[k]>1)):
            raise RuntimeError('T05_SCORES_NOT_FINITE')
        if np.max(np.abs(expit(s[k])-p[k]))>1e-8:raise RuntimeError('T05_RAW_SCORE_PROB_MISMATCH')
    sex=[]
    for rid in ids:
        x=manifest[rid]['sex'].strip().lower()
        if x in ('male','m'):sex.append('Male')
        elif x in ('female','f'):sex.append('Female')
        else:sex.append('Unknown')
    return Frame(np.asarray(ids),y,s,p,
                 np.asarray([manifest[r]['category_v2'] for r in ids]),np.asarray(sex))

def brier(q,y):
    q=np.asarray(q,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    if q.shape!=y.shape or not len(y):raise RuntimeError('T05_BRIER_INPUT_INVALID')
    return float(np.mean((q-y)**2))

def fit_linear(y,s):
    yy=np.asarray(y,dtype=np.int8);s=np.asarray(s,dtype=np.float64)
    if len(np.unique(yy))!=2:raise InvalidResample('CALIBRATION_SINGLE_CLASS')
    if not np.isfinite(s).all():raise InvalidResample('SCORE_NONFINITE')
    model=LogisticRegression(penalty=None,solver='lbfgs',max_iter=1000,tol=1e-10)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning)
            warnings.filterwarnings('ignore',category=FutureWarning,module=r'sklearn.*')
            model.fit(s.reshape(-1,1),yy)
    except Exception as e:raise InvalidResample('CALIBRATION_FIT_FAILED_'+type(e).__name__) from e
    a=float(model.intercept_[0]);b=float(model.coef_[0,0])
    if not np.isfinite([a,b]).all():raise InvalidResample('CALIBRATION_COEF_NONFINITE')
    return a,b

def fit_offset(y,s):
    """Unpenalized intercept MLE with known slope exactly 1; offset(s)."""
    yy=np.asarray(y,dtype=np.int8);s=np.asarray(s,dtype=np.float64)
    if len(np.unique(yy))!=2:raise InvalidResample('OFFSET_SINGLE_CLASS')
    if not np.isfinite(s).all():raise InvalidResample('OFFSET_SCORE_NONFINITE')
    def gradient(a):return float(np.sum(expit(a+s)-yy))
    lower=-1000.-float(np.max(np.abs(s)))
    upper=1000.+float(np.max(np.abs(s)))
    try:a=float(brentq(gradient,lower,upper,xtol=1e-12))
    except Exception as e:raise InvalidResample('OFFSET_FIT_FAILED_'+type(e).__name__) from e
    return a

def pnull_formula(pi_af,pi_all):
    return pi_all*(1-pi_af)**2+(1-pi_all)*pi_af**2-pi_all*(1-pi_all)

def evaluate(cal,test,thresholds,full_cell_diagnostics=True,sex=True):
    """Return flat numeric metric map and recalibration predictions for deterministic figures."""
    for d in (cal,test):
        if len(d)==0:raise InvalidResample('EMPTY_RESAMPLE')
        if any(len(np.unique(d.y[k]))!=2 for k in ('AF','ALL')):raise InvalidResample('CLASS_ABSENT')
    q0={k:float(np.mean(cal.y[k])) for k in ('AF','ALL')}
    null_brier={k:brier(np.full(len(test),q0[k]),test.y['ALL']) for k in ('AF','ALL')}
    pnull=null_brier['AF']-null_brier['ALL']
    metrics={};probs={};offset_probs={}
    for model in MODELS:
        s_cal=cal.s[model];s_test=test.s[model]
        linear={};q={};q_offset={}
        for k in ('AF','ALL'):
            a,b=fit_linear(cal.y[k],s_cal)
            linear[k]=(a,b)
            q[k]=expit(a+b*s_test)
            offset=fit_offset(cal.y[k],s_cal)
            q_offset[k]=expit(offset+s_test)
            metrics[f'{model}.fit_{k}.intercept']=a
            metrics[f'{model}.fit_{k}.slope']=b
            metrics[f'{model}.offset_{k}.intercept']=offset
        cells={};offset_cells={}
        for cell,(fit_rule,test_rule) in CELLS.items():
            cells[cell]=brier(q[fit_rule],test.y[test_rule])
            offset_cells[cell]=brier(q_offset[fit_rule],test.y[test_rule])
            metrics[f'{model}.{cell}.brier']=cells[cell]
            metrics[f'{model}.{cell}.intercept_only_brier']=offset_cells[cell]
            if full_cell_diagnostics:
                # logit(sigmoid(a+b*s)) is a+b*s; avoids clipping of extreme logits.
                a,b=linear[fit_rule];model_logit=a+b*s_test
                inter,slope=fit_linear(test.y[test_rule],model_logit)
                intercept_offset=fit_offset(test.y[test_rule],model_logit)
                metrics[f'{model}.{cell}.test_cal_intercept']=intercept_offset
                metrics[f'{model}.{cell}.test_cal_slope']=slope
                metrics[f'{model}.{cell}.AUPRC']=float(average_precision_score(test.y[test_rule],s_test))
                threshold=thresholds[model]
                pos=(s_test>=threshold)
                yy=test.y[test_rule]
                metrics[f'{model}.{cell}.sensitivity']=float(np.sum(pos & (yy==1))/np.sum(yy==1))
                metrics[f'{model}.{cell}.specificity']=float(np.sum((~pos) & (yy==0))/np.sum(yy==0))
                aflo=test.category=='AFL_only'
                metrics[f'{model}.{cell}.AFL_only_positive']=int(np.sum(aflo & pos))
                metrics[f'{model}.{cell}.AFL_only_negative']=int(np.sum(aflo & (~pos)))
        pm=cells['C2']-cells['C3'];e=pm-pnull
        metrics[f'{model}.P_model']=pm
        metrics[f'{model}.P_null']=pnull
        metrics[f'{model}.E']=e
        metrics[f'{model}.E_over_P_null']=float(e/pnull) if abs(pnull)>1e-15 else float('nan')
        io_pm=offset_cells['C2']-offset_cells['C3'];io_e=io_pm-pnull
        metrics[f'{model}.IO.P_model']=io_pm
        metrics[f'{model}.IO.P_null']=pnull
        metrics[f'{model}.IO.E']=io_e
        metrics[f'{model}.IO.E_over_P_null']=float(io_e/pnull) if abs(pnull)>1e-15 else float('nan')
        for k in ('AF','ALL'):
            metrics[f'{model}.SOURCE.{k}.brier']=brier(test.raw_prob[model],test.y[k])
        probs[model]=q;offset_probs[model]=q_offset
    for k in ('M1','M2'):
        for c in BETWEEN_CELLS:
            metrics[f'D_M3_minus_{k}.{c}']=metrics[f'M3.{c}.brier']-metrics[f'{k}.{c}.brier']
    if sex:
        for group in SEXES:
            mask=test.sex==group
            if not np.any(mask):continue
            yy=test.y['ALL'][mask]
            null_af=brier(np.full(int(sum(mask)),q0['AF']),yy)
            null_all=brier(np.full(int(sum(mask)),q0['ALL']),yy)
            np_pen=null_af-null_all
            pm=brier(probs['M3']['AF'][mask],yy)-brier(probs['M3']['ALL'][mask],yy)
            ee=pm-np_pen
            prefix='SEX_'+group+'.'
            metrics[prefix+'M3.P_model']=pm
            metrics[prefix+'M3.P_null']=np_pen
            metrics[prefix+'M3.E']=ee
            metrics[prefix+'M3.E_over_P_null']=float(ee/np_pen) if abs(np_pen)>1e-15 else float('nan')
            for cell,(fit_rule,rule) in CELLS.items():
                if cell not in BETWEEN_CELLS:continue
                for k in ('M1','M2'):
                    metrics[prefix+f'D_M3_minus_{k}.{cell}']=(
                      brier(probs['M3'][fit_rule][mask],test.y[rule][mask])-
                      brier(probs[k][fit_rule][mask],test.y[rule][mask]))
    return metrics,probs

def ci(series):
    a=np.asarray([x for x in series if np.isfinite(x)],dtype=np.float64)
    if not len(a):return 'NA','NA'
    lo,hi=np.percentile(a,[2.5,97.5],method='linear')
    return f'{lo:.12g}',f'{hi:.12g}'

def val(x):
    if x is None or not np.isfinite(x):return 'NA'
    return f'{float(x):.12g}'
