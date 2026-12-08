import unittest, numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from t08_extension import waveform, raw_array_hash, georgia_stem
from t08_extension import eligible, split_rows, qc, scope_guard, score_ids, category, float32_first

def row(i,a=0,b=0,pid=None):
    return dict(record_id=f'A{i:05d}',patient_id=pid or str(i),y_AF=a,afl=b,y_ALL=int(a or b),category=category(a,b),fs_hz='500',n_leads='12',duration_s='10',readable=True,age_group='age_ge_18',label_valid=True)

class Tests(unittest.TestCase):
    def test_split(self):
        rows=[row(i,i%2,(i//2)%2) for i in range(21)]
        a=split_rows(rows,'SPH'); self.assertEqual(a,split_rows(rows[::-1],'SPH'))
        for c in set(r['category'] for r in rows):
            z=[r for r in a if r['category']==c]; self.assertEqual(sum(r['split']=='calibration' for r in z),len(z)//2)
    def test_all_duplicates_and_patient(self):
        rows=[row(1),row(2),row(3,pid='p'),row(4,pid='p'),row(5)]
        r,f=eligible(rows,'SPH',{'A00001','A00002'}); self.assertEqual([x['record_id'] for x in r],['A00003','A00005']); self.assertEqual(sum(x['n_removed'] for x in f),3)
    def test_non500_stops(self):
        r=row(1); r['fs_hz']='250'; self.assertRaises(RuntimeError,eligible,[r],'SPH',set())
    def test_seal(self):
        a={'a'}; b={'b'}; scope_guard(dict(record_id='a',split='calibration'),a,b)
        self.assertRaises(RuntimeError,scope_guard,dict(record_id='b',split='calibration'),a,b)
        self.assertRaises(RuntimeError,score_ids,[dict(record_id='b')],a,b)
        score_ids([dict(record_id='a')],a,b)
    def test_float16_overflow(self):
        x=np.tile(np.array([1000,-1000],dtype=np.float16),2500)[:,None].repeat(12,axis=1)
        with np.errstate(over='ignore'): self.assertTrue(np.isinf(np.std(x[:,0])))
        self.assertEqual(float32_first(x).dtype,np.float32)
        with np.errstate(over='raise'): self.assertEqual(qc(x)['flat'],0)
        self.assertEqual(qc(np.ones((5000,12),dtype=np.float16))['flat'],1)
    def test_sph_reader_and_guard(self):
        import h5py
        with TemporaryDirectory() as d:
            raw=Path(d); dest=raw/'SPH_figshare_5779802_v1/extracted_records'; dest.mkdir(parents=True)
            x=np.ones((12,5001),dtype=np.float16)
            with h5py.File(dest/'A00001.h5','w') as f: f.create_dataset('ecg',data=x)
            r=dict(record_id='A00001',split='calibration',raw_hash=raw_array_hash(x.T))
            y=waveform(r,'SPH',raw,{'A00001'},{'A00002'}); self.assertEqual(y.shape,(5000,12)); self.assertEqual(y.dtype,np.float32)
            with patch('t08_extension.read_ecg',side_effect=AssertionError('must not open')) as mock:
                self.assertRaises(RuntimeError,waveform,dict(r,record_id='A00002',split='test'),'SPH',raw,{'A00001'},{'A00002'})
                mock.assert_not_called()
    def test_georgia_path(self):
        with TemporaryDirectory() as d:
            raw=Path(d); folder=raw/'CinC2021_v1.0.3/training/georgia/g1'; folder.mkdir(parents=True)
            for ext in ('.hea','.mat'): (folder/('E00004'+ext)).touch()
            r=dict(record_id='georgia:E00004',source_folder='training/georgia/g1',split='calibration')
            self.assertEqual(georgia_stem(raw,r),folder/'E00004')
            for bad in ('georgia/g1','training/cpsc_2018/g1','training/georgia/../cpsc_2018','training/georgia2/g1','/training/georgia/g1'):
                self.assertRaises(RuntimeError,georgia_stem,raw,dict(r,source_folder=bad))
            self.assertRaises(RuntimeError,georgia_stem,raw,dict(r,record_id='georgia:../E00004'))
            with patch('t08_extension.georgia_stem') as guard:
                self.assertRaises(RuntimeError,waveform,dict(r,split='test'),'GEORGIA',raw,set(),{r['record_id']})
                guard.assert_not_called()
    def test_short_and_age(self):
        a,b,c=row(1),row(2),row(3); a['duration_s']='9.99'; b['age_group']='missing'; r,f=eligible([a,b,c],'GEORGIA',set()); self.assertEqual(len(r),1)

if __name__=='__main__': unittest.main()
