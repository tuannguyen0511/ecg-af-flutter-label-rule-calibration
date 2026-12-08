import unittest
import numpy as np
import t10c_repair_inspect as m
class Test(unittest.TestCase):
    def test_normal(self):
        z=m.metrics(np.zeros((5000,12)));self.assertEqual(z['required_height_mm'],78);self.assertEqual(len(z['contiguous_a4_proposal']),1)
    def test_large(self):
        a=np.zeros((5000,12));a[100,:]=20;a[110,:]=-20;z=m.metrics(a);self.assertTrue(z['single_row_too_tall']);self.assertIsNone(z['contiguous_a4_proposal'])
    def test_pages(self):
        a=np.zeros((5000,12));a[100,:]=5;a[110,:]=-5;z=m.metrics(a);self.assertGreater(len(z['contiguous_a4_proposal']),1)
    def test_nonfinite(self):
        a=np.array([[1.,np.nan],[np.inf,-np.inf],[2.,3.]]);z=m.array_info(a,['I','II']);self.assertEqual(z['nonfinite'],3);self.assertEqual(z['nan'],1);self.assertEqual(z['channels'][1]['first_nonfinite_sample'],0)
    def test_unauthorized(self):
        with self.assertRaisesRegex(RuntimeError,'UNAUTHORIZED_WAVEFORM'):m.inspect_read(None,'bad',set(),{'bad'},None)
    def test_counts(self):self.assertEqual(len(m.BLOCKS),28);self.assertNotIn(m.READ,m.BLOCKS)
if __name__=='__main__':unittest.main()
