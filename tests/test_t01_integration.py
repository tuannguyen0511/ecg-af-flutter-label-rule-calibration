"""Synthetic end-to-end B-H and deterministic fresh rerun; no real dataset included."""
from __future__ import annotations
import hashlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
try:
    import wfdb
except ImportError:
    sys.modules['wfdb']=types.ModuleType('wfdb')
    import wfdb
from t01_label_audit import audit


def synthetic_rdrecord(stem,physical=False):
    x=np.asarray([[0]*12,[1]*12]*5,dtype=(np.float64 if physical else np.int16))
    rec=types.SimpleNamespace(fs=100.0 if 'low' in stem else 500.0,
                              d_signal=None if physical else x,
                              p_signal=x if physical else None,
                              sig_name=['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6'],
                              units=['mV']*12,fmt=['16']*12)
    return rec


class TestSyntheticT01Pipeline(unittest.TestCase):
    def test_b_to_h_twice_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            research=Path(tmp)/'NCHU_5090_Research'
            project=research/'NCHU_5090_A03';shared=research/'Shared_Data'
            for sub in ['configs','plan','outputs/T01','reports']:
                (project/sub).mkdir(parents=True,exist_ok=True)
            (project/'plan/03_Ke_hoach_ECG_12_chuyen_dao.md').write_text('ECG 12-lead v2\n')
            (project/'configs/t01_paths.yaml').write_bytes(
                (Path(__file__).resolve().parents[1]/'configs/t01_paths.yaml').read_bytes())
            for name,kind in [('PTB-XL_v1.0.3','ptb'),('LSAS-ECG_ecg-arrhythmia_v1.0.0','lsas')]:
                root=shared/'raw'/name/'top';root.mkdir(parents=True,exist_ok=True)
                checksums=shared/'checksums';checksums.mkdir(exist_ok=True)
                (checksums/(name+'.sha256')).write_text('synthetic fixture\n')
                if kind=='ptb':
                    (root/'ptbxl_database.csv').write_text(
                        'ecg_id,patient_id,age,sex,scp_codes,strat_fold,filename_lr,filename_hr\n'
                        '1,88,30,1,"{\'AFIB\': 100}",1,low/a,high/a\n'
                        '2,88,31,1,"{\'AFLT\': 50}",1,low/b,high/b\n')
                    (root/'scp_statements.csv').write_text(
                        'scp_code,description,rhythm\nAFIB,Atrial fibrillation,1\nAFLT,Atrial flutter,1\n')
                else:
                    (root/'ConditionNames_SNOMED-CT.csv').write_text(
                        'Snomed_CT,Full Name,Acronym\n'
                        '164889003,Atrial fibrillation,AF\n'
                        '164890007,Atrial flutter,AFL\n')
                    (root/'JS00001.hea').write_text(
                        'JS00001 12 500 10\n#Age: 40\n#Sex: Female\n#Dx: 164889003\n')
                    (root/'JS00002.hea').write_text(
                        'JS00002 12 500 10\n#Age: 50\n#Sex: Male\n#Dx: 164890007\n')
            (project/'outputs/T01/integrity_verification.csv').write_text(
                'dataset,mismatch_count,missing_count,ambiguous_count\n'
                'ptb,0,0,0\nlsas,0,0,0\n')
            with patch.object(wfdb,'rdrecord',synthetic_rdrecord,create=True):
                audit(project)
                manifest_before=(project/'outputs/T01/MANIFEST.sha256').read_bytes()
                audit(project,fresh=True)
                self.assertEqual(manifest_before,
                                 (project/'outputs/T01/MANIFEST.sha256').read_bytes())
            text=(project/'outputs/T01/counts_lsas.csv').read_text()
            self.assertIn('lsas,record,all,ALL,2,1,1,0,0,0',text)
            self.assertIn('PATIENT_KEY_NOT_FOUND',
                          (project/'outputs/T01/lsas_patient_key_evidence.csv').read_text())
            self.assertIn('0.450000000000',(project/'outputs/T01/delta_brier_lsas.csv').read_text())

if __name__=='__main__':unittest.main()
