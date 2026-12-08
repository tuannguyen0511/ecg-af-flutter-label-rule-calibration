"""Synthetic T05/T09 bootstrap variance readout, no model and no waveforms."""
import csv,math,sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from t09_pool import E_row

class TestPoolingInput(unittest.TestCase):
    def test_lsas_variance_2000_replications(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'outputs/T05';p.mkdir(parents=True)
            with (p/'primary_endpoint.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['model','metric','point_estimate'])
                w.writeheader();w.writerow(dict(model='M3',metric='M3.E',point_estimate='0.12'))
            vals=np.linspace(-.1,.1,2000)
            with (p/'bootstrap_replicates_m3.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['replicate','status','E'])
                w.writeheader()
                for i,v in enumerate(vals):w.writerow(dict(replicate=i+1,status='VALID',E=repr(float(v))))
            row=E_row(Path(d),'LSAS')
            self.assertEqual(row['bootstrap_requested'],2000)
            self.assertEqual(row['bootstrap_valid'],2000)
            self.assertAlmostEqual(row['variance'],float(np.var(vals,ddof=1)),places=14)
            self.assertAlmostEqual(row['E'],.12)
    def test_reject_excess_invalid_bootstrap(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'outputs/T05';p.mkdir(parents=True)
            with (p/'primary_endpoint.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['model','metric','point_estimate'])
                w.writeheader();w.writerow(dict(model='M3',metric='M3.E',point_estimate='0.12'))
            with (p/'bootstrap_replicates_m3.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['replicate','status','E']);w.writeheader()
                for i in range(2000):w.writerow(dict(replicate=i+1,status='VALID' if i<1979 else 'INVALID',E='0.1' if i<1979 else 'NA'))
            with self.assertRaises(RuntimeError):E_row(Path(d),'LSAS')

if __name__=='__main__':unittest.main()
