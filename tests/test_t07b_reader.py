import sys,unittest,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np,h5py
from t07b_sph import inspect_file,read_ecg,qc_array,probe_three,annotation,lead_axis
from t07b_common import canonical_digital_hash,raw_array_hash,LEADS

class ReaderTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
  self.base=Path(self.tmp.name)
 def put(self,name,x,attrs=None,path='ecg'):
  with h5py.File(self.base/name,'w') as f:
   d=f.create_dataset(path,data=x)
   for k,v in (attrs or {}).items():d.attrs[k]=v
  return self.base/name
 def test_integer_leads_first(self):
  x=np.arange(12*5000,dtype=np.int16).reshape((12,5000))
  p=self.put('A00001.h5',x,{'lead_names':','.join(LEADS),'unit':'mV'})
  z=inspect_file(p)
  self.assertEqual(z['selected_dataset'],'ecg');self.assertEqual(z['keys'],['ecg'])
  s,meta=read_ecg(p,z)
  self.assertEqual(s.shape,(5000,12));self.assertEqual(meta['lead_axis'],0)
  self.assertEqual(s[1,1],x[1,1]);self.assertEqual(meta['unit_verbatim'],'mV')
  q=qc_array(s,meta)
  self.assertEqual(q['sha256_t01_digital'],canonical_digital_hash(x.T))
  self.assertEqual(q['cross_t01_hash_comparable'],'YES')
  self.assertEqual(q['n_samples'],5000)
 def test_float_samples_first_no_forced_digital(self):
  x=np.arange(5000*12,dtype=np.float32).reshape(5000,12)
  p=self.put('A00002.h5',x)
  s,info=read_ecg(p)
  self.assertEqual(s.shape,(5000,12));self.assertEqual(info['unit_status'],'UNITS_NOT_DOCUMENTED')
  q=qc_array(s,info)
  self.assertEqual(q['sha256_t01_digital'],'')
  self.assertEqual(q['cross_t01_hash_comparable'],'NO_FLOAT_STORAGE')
  self.assertEqual(q['sha256_raw_array_v1'],raw_array_hash(x))
 def test_unknown_axis_fails(self):
  p=self.put('A00003.h5',np.zeros((12,12),dtype=np.int16))
  with self.assertRaisesRegex(ValueError,'AMBIGUOUS'):read_ecg(p)
 def test_unique_nested_hdf5_dataset(self):
  p=self.put('A00004.h5',np.arange(12*100,dtype=np.int16).reshape(12,100),path='waveforms/signals')
  s,meta=read_ecg(p)
  self.assertEqual(s.shape,(100,12));self.assertEqual(meta['dataset'],'waveforms/signals')
 def test_qc_nan_flat_clipping(self):
  x=np.random.default_rng(42).normal(size=(200,12)).astype('float64')
  x[:,0]=0;x[0,1]=np.nan
  res=qc_array(x,{},fs=500)
  self.assertEqual(res['any_nan'],1);self.assertEqual(res['nan_count'],1)
  self.assertGreaterEqual(res['flat_lead_count_t03'],1)
  self.assertGreaterEqual(res['clipping_lead_count_t03'],1)
 def test_probe_three(self):
  for i in range(1,4):self.put(f'A{i:05}.h5',np.ones((12,5000),dtype='int16'))
  p=probe_three([{'record_id':f'A{i:05}'} for i in range(1,4)],self.base)
  self.assertEqual([x['read_status'] for x in p],['OK']*3)
 def test_hash_dtype_aware(self):
  x=np.ones((20,12),dtype='int16')
  self.assertNotEqual(raw_array_hash(x),raw_array_hash(x.astype('float16')))
  with self.assertRaises(ValueError):canonical_digital_hash(x.astype('float16'))
 def test_lead_annotation(self):
  leads,unit=annotation({'lead_names':','.join(LEADS)}, {'units':'uV'})
  self.assertEqual(tuple(leads),LEADS);self.assertEqual(unit,'uV')
  self.assertEqual(lead_axis((12,5000)),0);self.assertEqual(lead_axis((5000,12)),1)

if __name__=='__main__':unittest.main()

class ProbeStopEvidenceTests(unittest.TestCase):
 def test_three_invalid_files_preserve_errors(self):
  with tempfile.TemporaryDirectory() as folder:
   rows=[{'record_id':f'A{i:05}'} for i in range(1,4)]
   for x in rows:
    with h5py.File(Path(folder)/(x['record_id']+'.h5'),'w') as f:
     f.create_dataset('bad',data=np.arange(40).reshape(4,10))
   probes=probe_three(rows,folder)
   self.assertTrue(all(p['read_status']=='ERROR' for p in probes))
   self.assertTrue(all(p['traceback'] for p in probes))
