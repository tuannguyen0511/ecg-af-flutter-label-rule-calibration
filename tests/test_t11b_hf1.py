import unittest,tempfile
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from t11b_run_hf1 import split,scope,scaler,prepare_restart
from t11b_pool_hf1 import pool_wrapper,deterministic_pooling,summed_bce,cuda_pool_smoke
class Tests(unittest.TestCase):
    def test_split(self):
        rows=[dict(record_id=str(i),af=str(i%2)) for i in range(100)];a=split(rows);self.assertEqual(a,split(rows[::-1]));self.assertEqual(sum(r['split']=='train' for r in a),80)
    def test_scope(self):
        with self.assertRaises(RuntimeError):scope(dict(record_id='x',split='internal_test'),{'x'},{'x'})
        with self.assertRaises(RuntimeError):scope(dict(record_id='x',split='calibration'),set(),{'x'})
    def test_scaler(self):
        x=np.arange(24,dtype=np.float32).reshape(2,12);r=dict(record_id='a',split='train');s=scaler([r],lambda _:x);np.testing.assert_allclose(s['mean'],np.zeros(12));np.testing.assert_allclose(s['sd'],x.std(0))
        with self.assertRaises(RuntimeError):scaler([dict(record_id='b',split='val')],lambda _:self.fail('read val'))
    def test_pool_equivalence(self):
        for fn,shape,size in [(F.adaptive_max_pool1d,(2,3,8),3),(F.adaptive_max_pool2d,(2,3,1,8),(1,3))]:
            x=torch.tensor([0.,4.,4.,1.,-1.,3.,3.,2.]).repeat(6).reshape(shape);a=x.clone().requires_grad_(True);b=x.clone().requires_grad_(True)
            u,ui=fn(a,size,return_indices=True);v,vi=pool_wrapper(fn,force_cpu=True)(b,size,return_indices=True);u.sum().backward();v.sum().backward()
            self.assertTrue(torch.equal(u,v));self.assertTrue(torch.equal(ui,vi));self.assertTrue(torch.equal(a.grad,b.grad))
    def test_context_restores_on_error(self):
        old=F.adaptive_max_pool1d
        with self.assertRaises(ValueError):
            with deterministic_pooling():
                self.assertIsNot(F.adaptive_max_pool1d,old);raise ValueError('test')
        self.assertIs(F.adaptive_max_pool1d,old)
    def test_summed_bce(self):
        z=torch.tensor([[.2,-.5],[1.,2.]],requires_grad=True);y=torch.tensor([[0.,1.],[1.,0.]])
        a=summed_bce(z,y);b=sum(F.binary_cross_entropy_with_logits(z[:,i],y[:,i]) for i in range(2));torch.testing.assert_close(a,b);torch.testing.assert_close(torch.autograd.grad(a,z)[0],torch.autograd.grad(b,z)[0])
    def test_archive(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);o=root/'outputs/T11B';m=root/'models/T11B';o.mkdir(parents=True);m.mkdir(parents=True)
            for f in ['eligibility.csv','split_cpsc.csv','frozen_receipts.json']:(o/f).write_bytes(f.encode())
            (m/'cpsc_scaler.json').write_bytes(b'scaler');(o/'unexpected').touch()
            with self.assertRaises(RuntimeError):prepare_restart(root)
            self.assertTrue((m/'cpsc_scaler.json').exists());(o/'unexpected').unlink();prepare_restart(root)
            self.assertEqual((m/'_superseded_hf0/cpsc_scaler.json').read_bytes(),b'scaler');self.assertEqual((o/'_superseded_hf0/split_cpsc.csv').read_bytes(),b'split_cpsc.csv')
            with self.assertRaises(RuntimeError):prepare_restart(root)
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_cuda(self):
        torch.use_deterministic_algorithms(True);cuda_pool_smoke()
if __name__=='__main__':unittest.main()
