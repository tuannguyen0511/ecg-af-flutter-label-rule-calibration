"""SPH source-code evidence, HDF5 structural probe, raw-array QC and provenance."""
from __future__ import annotations
import collections, json, re, traceback, zipfile
from pathlib import Path
from t07b_common import (LEADS,canonical_digital_hash,raw_array_hash,csv_rows,sha_file)

QC_COLS=['record_id','patient_id','label_category_t07','af','afl','age_group','fs_hz',
 'n_samples','duration_s','n_leads','hdf5_dataset','hdf5_original_shape','hdf5_original_dtype',
 'hdf5_lead_axis','lead_names','lead_order_matches_ptb','unit_status','unit_verbatim','gain_status','gain_verbatim',
 'nan_count','any_nan','flat_lead_count_t03','flat_lead_indices','clipping_lead_count_t03',
 'clipping_lead_indices','clipping_fraction_max','sha256_raw_array_v1','sha256_t01_digital',
 'cross_t01_hash_comparable','qc_status','qc_error']

CODE_EXTS={'.py','.txt','.ipynb','.m','.pdf','.zip'}

def code_item_evidence(files,raw):
 """Inspect downloaded official article 'Code for analyzing...' without fetching/extracting."""
 evidence=[]
 for item in files:
  name=item['name']; low=name.casefold()
  if (('code for analyzing' not in low and 'analyz' not in low and 'analysis code' not in low
       and not (Path(name).suffix.lower() in ('.py','.ipynb','.m') and name!='code.csv'))):continue
  p=Path(raw)/item['rel']
  if not p.is_file():raise RuntimeError('T07B_APPROVED_CODE_ITEM_MISSING '+item['rel'])
  row={'name':name,'relative_path':item['rel'],'sha256':sha_file(p),'type':p.suffix.lower(),'code_snippets':[]}
  if p.suffix.lower() in ('.py','.txt','.m','.ipynb') and p.stat().st_size<8*1024*1024:
   text=p.read_text('utf-8',errors='replace')
   row['code_snippets']=[f'{n}: {line[:280]}' for n,line in enumerate(text.splitlines(),1)
      if any(x in line.casefold() for x in ('h5py','h5file','["ecg"]',"['ecg']",'.transpose','np.array','500','unit'))][:32]
  elif p.suffix.lower()=='.zip':
   with zipfile.ZipFile(p) as f:
    names=[n for n in f.namelist() if not n.endswith('/')]
    row['archive_members']=names[:80]
    for member in names:
     if member.lower().endswith(('.py','.txt','.m')) and f.getinfo(member).file_size<3*1024*1024:
      lines=f.read(member).decode('utf-8','replace').splitlines()
      for n,line in enumerate(lines,1):
       if any(x in line.casefold() for x in ('h5py','["ecg"]',"['ecg']",'dataset','transpose')):
        row['code_snippets'].append(f'{member}:{n}: {line[:280]}')
        if len(row['code_snippets'])==32:break
  evidence.append(row)
 return evidence

def _attr(v):
 import numpy as np
 if isinstance(v,bytes):return v.decode('utf-8','replace')[:500]
 if isinstance(v,(str,int,float,bool)):return v if not isinstance(v,str) else v[:500]
 if isinstance(v,np.generic):return _attr(v.item())
 if isinstance(v,np.ndarray):return [_attr(z) for z in v.ravel()[:24]]
 return str(v)[:500]

def _attrs(obj):return {str(k):_attr(obj.attrs[k]) for k in sorted(obj.attrs.keys())[:40]}

def inspect_file(path):
 import h5py
 result={'file':Path(path).name,'keys':[],'file_attrs':{},'objects':[],'selected_dataset':'',
         'error':'','traceback':''}
 try:
  with h5py.File(path,'r') as f:
   result['keys']=sorted(str(k) for k in f.keys())
   result['file_attrs']=_attrs(f)
   def visitor(name,obj):
    item={'path':name,'hdf5_type':'dataset' if isinstance(obj,h5py.Dataset) else 'group',
          'attrs':_attrs(obj)}
    if isinstance(obj,h5py.Dataset):item.update(shape=list(obj.shape),dtype=str(obj.dtype))
    result['objects'].append(item)
   f.visititems(visitor)
   if 'ecg' in f and isinstance(f['ecg'],h5py.Dataset):result['selected_dataset']='ecg'
   else:
    candidates=[x['path'] for x in result['objects'] if x['hdf5_type']=='dataset' and
                len(x.get('shape',[]))==2 and 12 in x['shape'] and x['shape'][0]!=x['shape'][1]]
    if len(candidates)==1:result['selected_dataset']=candidates[0]
    else:raise ValueError('HDF5_ECG_DATASET_NOT_UNAMBIGUOUS candidates='+repr(candidates))
 except Exception as e:
  result['error']=type(e).__name__+': '+str(e)
  result['traceback']=''.join(traceback.format_exception(type(e),e,e.__traceback__))[-6500:]
 return result

def lead_axis(shape):
 if len(shape)!=2 or (shape[0]==12)==(shape[1]==12):
  raise ValueError('HDF5_LEAD_AXIS_AMBIGUOUS_OR_NOT_12 '+repr(tuple(shape)))
 return 0 if shape[0]==12 else 1

def _decode_leads(value):
 if isinstance(value,list):names=[str(x).strip() for x in value]
 elif isinstance(value,str):
  s=value.strip()
  if s.startswith('['):
   try:names=list(json.loads(s))
   except ValueError:names=[]
  else:names=[x.strip() for x in re.split(r'[,;|]+',s)] if any(x in s for x in ',;|') else s.split()
 else:names=[]
 return names if len(names)==12 else []

def annotation(attrs1,attrs2):
 a={str(k).casefold():v for source in (attrs1,attrs2) for k,v in source.items()}
 names=[]
 for key in ('lead_names','leads','lead_order','channel_names','channels'):
  names=_decode_leads(a.get(key))
  if names:break
 unit=None
 for key in ('unit','units','signal_unit','ecg_unit'):
  val=a.get(key)
  if isinstance(val,str) and val.strip():unit=val.strip();break
 return names,unit

def read_ecg(path,probe=None):
 """Read stored samples unchanged; caller receives samples-by-leads view."""
 import h5py, numpy as np
 evidence=probe if probe is not None else inspect_file(path)
 if evidence['error']:raise ValueError('SPH_HDF5_INSPECTION_FAILED '+evidence['error'])
 dataset=evidence['selected_dataset']
 with h5py.File(path,'r') as f:
  obj=f[dataset]
  x=np.asarray(obj[()])
  if x.ndim!=2:raise ValueError('SPH_ECG_NOT_2D')
  axis=lead_axis(x.shape)
  if not (np.issubdtype(x.dtype,np.integer) or np.issubdtype(x.dtype,np.floating)):
   raise ValueError('SPH_ECG_NOT_NUMERIC '+str(x.dtype))
  if np.issubdtype(x.dtype,np.complexfloating):raise ValueError('SPH_COMPLEX_FORBIDDEN')
  attrs1=_attrs(f);attrs2=_attrs(obj)
 names,unit=annotation(attrs1,attrs2)
 attr_map={str(k).casefold():v for a in (attrs1,attrs2) for k,v in a.items()}
 gain_value=next((attr_map[k] for k in ('gain','adc_gain','scale','scaling_factor') if k in attr_map),None)
 samples=x.T if axis==0 else x
 return samples,{'dataset':dataset,'lead_axis':axis,'original_shape':list(x.shape),
                 'original_dtype':str(x.dtype),'lead_names':names,
                 'unit_verbatim':unit or '', 'unit_status':'DOCUMENTED_IN_HDF5_ATTR' if unit else 'UNITS_NOT_DOCUMENTED',
                 'gain_status':'DOCUMENTED_IN_HDF5_ATTR' if gain_value is not None else 'GAIN_NOT_DOCUMENTED',
                 'gain_verbatim':str(gain_value) if gain_value is not None else ''}

def qc_array(samples,info,fs=500,flat=1e-6,clip_fraction=0.01):
 import numpy as np
 x=np.asarray(samples)
 if x.ndim!=2 or x.shape[1]!=12 or x.shape[0]<=0:raise ValueError('SPH_SIGNAL_SHAPE_INVALID '+repr(x.shape))
 n,l=x.shape;nan=int(np.isnan(x).sum());flat_ids=[];clip_ids=[];maxfrac=0.
 for j in range(l):
  z=x[:,j];finite=z[np.isfinite(z)]
  if finite.size==0:continue
  if float(np.std(finite))<flat:flat_ids.append(str(j+1))
  mn,mx=finite.min(),finite.max()
  f=float(np.count_nonzero((finite==mn)|(finite==mx)))/len(finite)
  maxfrac=max(maxfrac,f)
  if f>=clip_fraction:clip_ids.append(str(j+1))
 comparable=np.issubdtype(x.dtype,np.integer)
 return {'fs_hz':fs,'n_samples':n,'duration_s':f'{n/fs:.8f}','n_leads':l,
  'nan_count':nan,'any_nan':int(nan>0),'flat_lead_count_t03':len(flat_ids),
  'flat_lead_indices':'|'.join(flat_ids),'clipping_lead_count_t03':len(clip_ids),
  'clipping_lead_indices':'|'.join(clip_ids),'clipping_fraction_max':f'{maxfrac:.12f}',
  'sha256_raw_array_v1':raw_array_hash(x),'sha256_t01_digital':canonical_digital_hash(x) if comparable else '',
  'cross_t01_hash_comparable':'YES' if comparable else 'NO_FLOAT_STORAGE'}

def probe_three(rows,base):
 probes=[]
 for row in rows[:3]:
  rid=row['record_id'];p=Path(base)/(rid+'.h5');d=inspect_file(p)
  if not d['error']:
   try:
    data,meta=read_ecg(p,d)
    d.update(read_status='OK',axis_order='LEADS_FIRST' if meta['lead_axis']==0 else 'SAMPLES_FIRST',
      normalized_in_memory_shape=list(data.shape),units=meta['unit_status'],unit_verbatim=meta['unit_verbatim'],
      gain_status=meta['gain_status'],gain_verbatim=meta['gain_verbatim'])
   except Exception as e:
    d['read_status']='ERROR';d['error']=type(e).__name__+': '+str(e)
    d['traceback']=''.join(traceback.format_exception(type(e),e,e.__traceback__))[-6500:]
  else:d['read_status']='ERROR'
  probes.append(d)
 return probes

def scan_all(rows,base,probes):
 results=[];errors=[];success=0;total=len(rows)
 probe_lookup={x['file']:x for x in probes}
 for i,lab in enumerate(rows,1):
  rid=lab['record_id'];p=Path(base)/(rid+'.h5')
  item={k:'' for k in QC_COLS}
  item.update(record_id=rid,patient_id=lab['patient_id'],label_category_t07=lab['category'],
    af=lab['af'],afl=lab['afl'],age_group=lab['age_group'],qc_status='ERROR')
  try:
   data,meta=read_ecg(p,probe_lookup.get(p.name))
   qc=qc_array(data,meta)
   name=meta['lead_names']
   item.update(qc, hdf5_dataset=meta['dataset'],hdf5_original_shape='x'.join(map(str,meta['original_shape'])),
       hdf5_original_dtype=meta['original_dtype'],hdf5_lead_axis=meta['lead_axis'],
       lead_names='|'.join(name) if name else 'NOT_DOCUMENTED',
       lead_order_matches_ptb=int(tuple(name)==LEADS) if name else 'NOT_DOCUMENTED',
       unit_status=meta['unit_status'],unit_verbatim=meta['unit_verbatim'],
       gain_status=meta['gain_status'],gain_verbatim=meta['gain_verbatim'],qc_status='OK')
   success+=1
  except Exception as e:
   item['qc_error']=type(e).__name__+': '+str(e)[:350]
   if len(errors)<3:errors.append({'record_id':rid,'error':item['qc_error'],
        'traceback':' '.join(traceback.format_exception(type(e),e,e.__traceback__))[-4500:]})
  results.append(item)
  if i%2000==0:print(f'T07B_SPH_QC_PROGRESS={i}/{total} unreadable={i-success}',flush=True)
 print(f'T07B_SPH_QC_COMPLETE readable={success} unreadable={total-success} total={total}',flush=True)
 return results,errors
