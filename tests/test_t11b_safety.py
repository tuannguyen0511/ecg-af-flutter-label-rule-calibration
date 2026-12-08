import unittest
import numpy as np
from t11b_run import split,scope,scaler
class Tests(unittest.TestCase):
    def test_split(self):
        rows=[dict(record_id=str(i),af=str(i%2)) for i in range(100)];a=split(rows);self.assertEqual(a,split(rows[::-1]));self.assertEqual(sum(r['split']=='train' for r in a),80)
    def test_scope(self):
        with self.assertRaises(RuntimeError):scope(dict(record_id='x',split='internal_test'),{'x'},{'x'})
        with self.assertRaises(RuntimeError):scope(dict(record_id='x',split='calibration'),set(),{'x'})
    def test_scaler(self):
        x=np.arange(24,dtype=np.float32).reshape(2,12);r=dict(record_id='a',split='train');s=scaler([r],lambda _:x);np.testing.assert_allclose(s['mean'],np.zeros(12));np.testing.assert_allclose(s['sd'],x.std(0))
        with self.assertRaises(RuntimeError):scaler([dict(record_id='b',split='val')],lambda _:self.fail('read val'))
if __name__=='__main__':unittest.main()
