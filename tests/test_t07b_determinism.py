import sys,unittest,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from t07b_common import (csv_blob,json_blob,emit_outputs,verify_manifest,sha_file,
      write_immutable,canonical_digital_hash)

class ArtifactTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
  self.root=Path(self.tmp.name)
 def test_deterministic_manifest_and_repeat(self):
  blobs={'a.csv':csv_blob(['x','y'],[{'x':1,'y':'v'}]),'b.json':json_blob({'x':[3,2,1]})}
  x=emit_outputs(self.root,blobs);y=emit_outputs(self.root,blobs,True)
  self.assertEqual(x,y);self.assertEqual(len(verify_manifest(self.root/'outputs/T07b')),2)
  self.assertTrue((self.root/'outputs/T07b/MANIFEST.sha256').is_file())
 def test_no_overwrite_conflicting_outputs(self):
  p=self.root/'test.csv';write_immutable(p,b'x\n')
  with self.assertRaisesRegex(RuntimeError,'CONFLICT'):write_immutable(p,b'y\n')
 def test_fresh_never_creates(self):
  with self.assertRaisesRegex(RuntimeError,'MISSING'):emit_outputs(self.root,{'a.csv':b'a\n'},True)
 def test_zero_hash_invalid(self):
  import numpy as np
  with self.assertRaises(ValueError):canonical_digital_hash(np.zeros((12,10),dtype=float))

if __name__=='__main__':unittest.main()
