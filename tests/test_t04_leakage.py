"""T04 LSAS test exclusion at source-row join and signal boundary."""
import csv,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from t04_score import enumerate_scoreable
from t04_signal import median_center,apply_scaler

class LeakageTests(unittest.TestCase):
    def test_sealed_test_no_header_or_waveform_exists(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);o=root/'outputs/T04';o.mkdir(parents=True)
            t02=root/'outputs/T02';t02.mkdir(parents=True)
            raw=root/'raw';(raw/'WFDBRecords/01/010').mkdir(parents=True)
            (raw/'WFDBRecords/11/110').mkdir(parents=True)
            (raw/'WFDBRecords/01/010/cal.hea').write_text('dummy',encoding='ascii')
            (raw/'WFDBRecords/11/110/audit.hea').write_text('dummy',encoding='ascii')
            # Sealed test has NO waveform/header on disk. Success proves no file access attempted.
            with (o/'a4_split_manifest.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['record_id','set_type','split_a4','batch_1','category_v2']);w.writeheader()
                w.writerows([dict(record_id='WFDBRecords/01/010/cal',set_type='a4_primary',split_a4='calibration',batch_1='01',category_v2='AF_only'),
                             dict(record_id='WFDBRecords/01/010/test',set_type='a4_primary',split_a4='test',batch_1='01',category_v2='neither'),
                             dict(record_id='WFDBRecords/11/110/audit',set_type='a4_audit',split_a4='',batch_1='11',category_v2='AFL_only')])
            with (t02/'lsas_labels_v2.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['record_id','source_header','category_v2','batch_1','af_code_present','afl_code_present']);w.writeheader()
                w.writerows([dict(record_id='WFDBRecords/01/010/cal',source_header='WFDBRecords/01/010/cal.hea',category_v2='AF_only',batch_1='01',af_code_present='1',afl_code_present='0'),
                             dict(record_id='WFDBRecords/01/010/test',source_header='DOES_NOT_EXIST.hea',category_v2='neither',batch_1='01',af_code_present='0',afl_code_present='0'),
                             dict(record_id='WFDBRecords/11/110/audit',source_header='WFDBRecords/11/110/audit.hea',category_v2='AFL_only',batch_1='11',af_code_present='0',afl_code_present='1')])
            permitted,skipped=enumerate_scoreable(root,raw)
            self.assertEqual(len(permitted),2);self.assertEqual(len(skipped),1)
            self.assertTrue(set(r['record_id'] for r in permitted).isdisjoint(skipped))
    def test_scaler_preprocessing_nan_zero_after_scale(self):
        import numpy as np
        raw=np.random.default_rng(0).normal(size=(5000,12))
        raw[0,0]=float('nan')
        z,affected=apply_scaler(raw,np.zeros(12),np.ones(12))
        self.assertEqual(z.shape,(12,5000));self.assertEqual(affected,1);self.assertTrue(np.isfinite(z).all())

if __name__=='__main__':unittest.main()
