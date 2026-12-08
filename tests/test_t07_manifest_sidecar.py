"""Regression tests for the T01 unlisted Markdown dictionary sidecar."""
import hashlib,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from t07_common import verify_manifest,verify_t01_label_dictionary,digest

class T01AncillaryManifestTests(unittest.TestCase):
 def fixture(self,root):
  folder=root/'outputs/T01';folder.mkdir(parents=True)
  raw=b'field\nvalue\n';(folder/'label_dictionary.csv').write_bytes(raw)
  (folder/'MANIFEST.sha256').write_text(hashlib.sha256(raw).hexdigest()+'  label_dictionary.csv\n',encoding='ascii')
  (folder/'label_dictionary.md').write_text('# T01 label dictionary\n',encoding='utf-8')
  return folder
 def test_allow_exact_t01_markdown_while_verifying_csv(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);folder=self.fixture(root)
   self.assertEqual(len(verify_manifest(folder/'MANIFEST.sha256',other_allowed=('label_dictionary.md',))),1)
   self.assertEqual(verify_t01_label_dictionary(root),digest(folder/'label_dictionary.md'))
 def test_no_allowlist_rejects_sidecar(self):
  with tempfile.TemporaryDirectory() as d:
   folder=self.fixture(Path(d))
   with self.assertRaisesRegex(RuntimeError,'T07_MANIFEST_UNLISTED_FILE'):
    verify_manifest(folder/'MANIFEST.sha256')
 def test_unrelated_file_still_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   folder=self.fixture(Path(d));(folder/'unknown.txt').write_text('unlisted')
   with self.assertRaisesRegex(RuntimeError,'T07_MANIFEST_UNLISTED_FILE'):
    verify_manifest(folder/'MANIFEST.sha256',other_allowed=('label_dictionary.md',))
 def test_original_csv_checksum_still_enforced(self):
  with tempfile.TemporaryDirectory() as d:
   folder=self.fixture(Path(d));(folder/'label_dictionary.csv').write_text('tampered')
   with self.assertRaisesRegex(RuntimeError,'T07_MANIFEST_FILE_MISMATCH'):
    verify_manifest(folder/'MANIFEST.sha256',other_allowed=('label_dictionary.md',))
 def test_sidecar_digest_detects_changes(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);folder=self.fixture(root);before=verify_t01_label_dictionary(root)
   (folder/'label_dictionary.md').write_text('# altered')
   self.assertNotEqual(before,verify_t01_label_dictionary(root))
 def test_sidecar_missing_fails(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);folder=self.fixture(root);(folder/'label_dictionary.md').unlink()
   with self.assertRaisesRegex(RuntimeError,'SIDECAR_INVALID'):
    verify_t01_label_dictionary(root)

if __name__=='__main__':unittest.main()
