"""E1 no-fastai port and upstream source integrity checks (synthetic only)."""
import sys,unittest,hashlib,zipfile,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

class E1PortTests(unittest.TestCase):
    def test_independent_parameter_formula(self):
        from t04_xresnet1d import independent_upstream_param_count
        self.assertEqual(independent_upstream_param_count(12,2),1_806_722)

    def test_instantiated_port_count_and_no_fastai(self):
        from t04_xresnet1d import xresnet1d101,independent_upstream_param_count
        import inspect
        model=xresnet1d101(input_channels=12,num_classes=2)
        self.assertEqual(sum(p.numel() for p in model.parameters()),independent_upstream_param_count(12,2))
        self.assertEqual(len(model[4]),3)
        self.assertEqual(len(model[5]),4)
        self.assertEqual(len(model[6]),23)
        self.assertEqual(len(model[7]),3)

    def test_reject_unapproved_architecture_options(self):
        from t04_xresnet1d import xresnet1d101
        with self.assertRaises(ValueError): xresnet1d101(widen=2)

    def test_git_blob_references_pinned(self):
        from t04_e1_support import COMMIT,FILES
        self.assertEqual(COMMIT,'cdbf4e66d7e57d9b6a2657b6024716212b8d0afa')
        self.assertEqual(FILES['code/models/xresnet1d.py'],'5b41427668076363ece1787cb24465de9c1c208c')
        self.assertEqual(FILES['code/models/basic_conv1d.py'],'dd666482583fa705006d57e8728e7e25c0a6d6e8')

    def test_reject_unpinned_archive(self):
        from t04_e1_support import archive_extract
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/'bad.zip'
            with zipfile.ZipFile(a,'w') as z:
                z.writestr('ecg_ptbxl_benchmarking-'+('c'*40)+'/code/models/xresnet1d.py','incorrect')
                z.writestr('ecg_ptbxl_benchmarking-'+('c'*40)+'/code/models/basic_conv1d.py','incorrect')
            with self.assertRaises(RuntimeError):archive_extract(a,Path(d)/'repo')

if __name__=='__main__':unittest.main()
