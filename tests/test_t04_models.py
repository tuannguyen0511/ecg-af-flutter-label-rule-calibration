"""Numerical feature imputation and fold-9 threshold tests (synthetic only)."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from t04_model import design_features,youden_threshold,patient_bootstrap

class ModelTests(unittest.TestCase):
    def test_qrs_failure_features_train_only_median_imputation(self):
        records=[dict(median_hr='60',sd_rr='0.1',rmssd='0.05',cv_rr='0.2',qrs_fail=0),
                 dict(median_hr='80',sd_rr='0.2',rmssd='0.06',cv_rr='0.3',qrs_fail=0),
                 dict(median_hr='',sd_rr='',rmssd='',cv_rr='',qrs_fail=1)]
        v,med=design_features(records,which='M2')
        self.assertEqual(v.shape,(3,5))
        self.assertAlmostEqual(med[0],70.)
        self.assertAlmostEqual(v[2,0],70.)
        self.assertEqual(v[2,-1],1)
        x,_=design_features([dict(median_hr='999',sd_rr='0.4',rmssd='0.3',cv_rr='0.3',qrs_fail=0)],median=med,which='M2')
        self.assertEqual(x[0,0],999)
    def test_youden_on_validation(self):
        result=youden_threshold([0,0,1,1],[-3,-2,2,3])
        self.assertAlmostEqual(result['youden_j'],1.)
        self.assertEqual(result['threshold_logit'],2.)
    def test_patient_bootstrap_groups(self):
        res=patient_bootstrap([0,0,1,1],[-2,-1,1,2],['P1','P1','P2','P2'],n=20,seed=1)
        self.assertEqual(set(res),{'AUROC','AUPRC','Brier','calibration_intercept','calibration_slope'})
        self.assertTrue(res['AUROC'][2]>=0)

if __name__=='__main__':unittest.main()
