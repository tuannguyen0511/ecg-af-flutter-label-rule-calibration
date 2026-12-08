"""Synthetic 3-study hand-worked DerSimonian-Laird validation."""
import math,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from t09_pool import dl

class TestPool(unittest.TestCase):
    def test_three_study_hand_computed(self):
        # E=[0.1,0.2,0.4], v=[0.01,0.02,0.03].
        # w=[100,50,100/3]; FE=2/11=0.181818181818...
        # Q=25/11=2.272727...; C=1200/11=109.090909...
        # tau^2=(Q-2)/C=0.0025; I^2=(Q-2)/Q=12%.
        x=dl([0.1,0.2,0.4],[0.01,0.02,0.03])
        self.assertEqual(x['k'],3)
        self.assertAlmostEqual(x['fixed_effect_E'],2/11,places=13)
        self.assertAlmostEqual(x['Q'],25/11,places=13)
        self.assertAlmostEqual(x['tau2'],0.0025,places=13)
        self.assertAlmostEqual(x['I2_percent'],12,places=12)
        self.assertAlmostEqual(x['pooled_E'],0.1881057268722467,places=13)
        self.assertEqual(x['prediction_df'],1)
        self.assertLess(x['ci_low_95'],x['pooled_E'])
        self.assertGreater(x['prediction_high_95'],x['ci_high_95'])
    def test_homogeneous_zero_tau(self):
        x=dl([0.1,0.1,0.1],[0.02,0.03,0.04])
        self.assertEqual(x['tau2'],0)
        self.assertEqual(x['I2_percent'],0)
        self.assertAlmostEqual(x['fixed_effect_E'],x['pooled_E'])
    def test_two_study_prediction_interval_na(self):
        x=dl([0.05,0.15],[0.01,0.02])
        self.assertIsNone(x['prediction_low_95'])
        self.assertIsNone(x['prediction_df'])
    def test_invalid_inputs_rejected(self):
        for y,v in [([1],[.1]),([1,2],[.1,0]),([1,2],[float('nan'),.1])]:
            with self.assertRaises(RuntimeError): dl(y,v)

if __name__=='__main__':unittest.main()
