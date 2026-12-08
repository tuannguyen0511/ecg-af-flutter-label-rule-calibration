"""A9 fixed signal processing; no models, no data paths."""
import numpy as np
from scipy.signal import butter, sosfiltfilt

FS=500; N=5000; LEADS=('I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6')
SOS=butter(3,[.5,40],btype='bandpass',fs=FS,output='sos')
class FeatureFail(Exception): pass

def filled(a):
    a=np.array(a,dtype=np.float64,copy=True)
    if a.shape!=(N,12): raise FeatureFail('SHAPE')
    missing=~np.isfinite(a); counts=missing.sum(axis=0)
    if counts[1]>250 or counts[6]>250: raise FeatureFail('NONFINITE_GT5_II_OR_V1')
    for j in np.flatnonzero(counts):
        ok=~missing[:,j]
        if ok.any(): a[~ok,j]=np.median(a[ok,j])
    return a,counts

def detect(a,counts,detector):
    for j in (1,10):
        if counts[j]>250:
            if j==10: raise FeatureFail('NONFINITE_GT5_QRS_V5')
            raise FeatureFail('NONFINITE_GT5_QRS_II')
        try: q=np.asarray(detector(a[:,j]),dtype=np.int64)
        except Exception: continue
        if q.ndim==1 and len(q)>=4 and np.all(np.diff(q)>0) and q[0]>=0 and q[-1]<N: return q,j
    raise FeatureFail('QRS_LT4_OR_DETECTION_FAILED')

def rr_features_from_beats(q):
    rr=np.diff(q)/FS
    if len(rr)<3 or np.any(rr<=0): raise FeatureFail('QRS_INVALID')
    return float(np.sqrt(np.mean(np.diff(rr)**2))/rr.mean()),float(rr.std(ddof=0)/rr.mean())

def filtered(x): return sosfiltfilt(SOS,x-np.median(x))

def align(q,x):
    a=[]
    for t in q:
        lo=max(0,t-30);hi=min(N,t+31)
        a.append(lo+int(np.argmax(np.abs(x[lo:hi]))))
    a=np.asarray(a,dtype=int)
    if np.any(np.diff(a)<=0): raise FeatureFail('FIDUCIAL_NONINCREASING')
    return a

def residual(x,r,rr_med):
    # Integer sample coordinates: half-open windows, floor right extent.
    post=min(225,int(np.floor(.70*rr_med*FS+1e-9)))
    if post<1: raise FeatureFail('WINDOW_EMPTY')
    windows=[]; values=np.full((len(r),50+post),np.nan)
    for i,t in enumerate(r):
        lo=max(0,t-50);hi=min(N,t+post,r[i+1]-50 if i+1<len(r) else N)
        if hi<=lo: raise FeatureFail('WINDOW_EMPTY')
        ix=np.arange(lo,hi)-t+50
        values[i,ix]=x[lo:hi];windows.append((lo,hi,ix))
    tpl=np.zeros(values.shape[1]);mask=np.isfinite(values).sum(axis=0)>=3
    tpl[mask]=np.nanmedian(values[:,mask],axis=0)
    y=x.copy()
    for lo,hi,ix in windows:
        k=np.arange(hi-lo);w=np.minimum(1,np.minimum(k/10,(hi-lo-1-k)/10))
        y[lo:hi]-=w*tpl[ix]
    return y

def spectrum(x):
    p=np.abs(np.fft.rfft((x-x.mean())*np.hanning(N),n=16384))**2
    f=np.fft.rfftfreq(16384,1/FS);band=(f>=3)&(f<=12)
    den=p[band].sum()
    if not np.isfinite(den) or den<=0: raise FeatureFail('SPECTRUM_ZERO_OR_NONFINITE')
    dom=float(f[np.flatnonzero(band)[np.argmax(p[band])]])
    conc=float(p[band&(abs(f-dom)<=.5)].sum()/den)
    return dom,conc

def extract(a,counts,detector):
    q,j=detect(a,counts,detector)
    rr=rr_features_from_beats(q); rr_med=np.median(np.diff(q))/FS
    x={k:filtered(a[:,k]) for k in set((1,6,j))}
    r=align(q,x[j]);f=np.asarray(rr+spectrum(residual(x[1],r,rr_med))+spectrum(residual(x[6],r,rr_med)))
    if not np.isfinite(f).all(): raise FeatureFail('FEATURE_NONFINITE')
    return f,j,len(q)
