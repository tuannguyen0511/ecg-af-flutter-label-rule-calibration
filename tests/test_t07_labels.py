"""T07 mandatory positive and negative examples for each locked label rule."""
import unittest,sys,tempfile,tarfile,csv,io
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from t07_labels import (label_sph,label_cinc,label_mimic,aha_codes,dx_codes,check_sph_dictionary,
                        category,age_group,id_block,extract_sph_tar,parse_hea,scan_sph,scan_cinc)

class LockedLabelRules(unittest.TestCase):
 def test_sph_af_positive(self):self.assertEqual(label_sph('50;1'),(True,False,True))
 def test_sph_af_negative(self):self.assertEqual(label_sph('1;12'),(False,False,True))
 def test_sph_afl_positive(self):self.assertEqual(label_sph('51+310'),(False,True,True))
 def test_sph_afl_negative(self):self.assertEqual(label_sph('50'),(True,False,True))
 def test_sph_both(self):self.assertEqual(label_sph('50;51'),(True,True,True))
 def test_sph_empty_invalid(self):self.assertEqual(label_sph(''),(False,False,False))
 def test_cinc_af_positive(self):self.assertEqual(label_cinc('164889003, 426783006'),(True,False,True))
 def test_cinc_af_negative(self):self.assertEqual(label_cinc('164890007'),(False,True,True))
 def test_cinc_afl_positive(self):self.assertEqual(label_cinc('164890007'),(False,True,True))
 def test_cinc_afl_negative(self):self.assertEqual(label_cinc('164889003'),(True,False,True))
 def test_cinc_unmapped_not_unreadable(self):self.assertEqual(label_cinc('8888888'),(False,False,True))
 def test_cinc_malformed_unreadable(self):self.assertEqual(label_cinc('abc'),(False,False,False))
 def test_mimic_af_positive(self):
  v=label_mimic(['machine says atrial fibrillation']);self.assertEqual((v['af'],v['afl']), (True,False))
 def test_mimic_af_negative(self):self.assertFalse(label_mimic(['sinus rhythm'])['af'])
 def test_mimic_afl_positive(self):self.assertTrue(label_mimic(['ATRIAL FLUTTER'])['afl'])
 def test_mimic_afl_negative(self):self.assertFalse(label_mimic(['sinus rhythm'])['afl'])
 def test_mimic_ambiguous_token(self):
  v=label_mimic(['AF / AFL, fib-flutter']);self.assertTrue(v['ambiguous'])
  self.assertFalse(v['af']);self.assertFalse(v['afl'])
 def test_mimic_missing_report(self):self.assertFalse(label_mimic(['','',''])['valid'])
 def test_age_handling(self):self.assertEqual(age_group('0'),'age_lt_18');self.assertEqual(age_group(''), 'missing')
 def test_code_dictionary_accept_and_wrong_code_reject(self):
  with tempfile.TemporaryDirectory() as tmp:
   f=Path(tmp)/'code.csv';f.write_text('Code,Description\n50,Atrial Fibrillation\n51,Atrial Flutter\n1,Normal\n')
   r=check_sph_dictionary(f);self.assertEqual([x['code'] for x in r],['50','51'])
   f.write_text('Code,Description\n50,Normal sinus rhythm\n51,Atrial Flutter\n')
   with self.assertRaisesRegex(RuntimeError,'CODE_NOT_CONFIRMED'):check_sph_dictionary(f)
 def test_hea_parsing(self):
  with tempfile.TemporaryDirectory() as tmp:
   f=Path(tmp)/'E00001.hea'
   f.write_text('E00001 12 500 5000\n#Age: 55\n#Sex: Male\n#Dx: 164889003,164890007\n')
   a,b,c,d,m=parse_hea(f)
   self.assertEqual((a,b,c,d,m['age'],m['dx']),('E00001',12,500.0,5000,'55','164889003,164890007'))
 def test_bad_tar_traversal(self):
  with tempfile.TemporaryDirectory() as tmp:
   tarpath=Path(tmp)/'x.tar'
   with tarfile.open(tarpath,'w') as archive:
    data=b'abc';info=tarfile.TarInfo('../A00001.h5');info.size=len(data)
    archive.addfile(info,io.BytesIO(data))
   with self.assertRaisesRegex(RuntimeError,'TRAVERSAL'):extract_sph_tar(tarpath,Path(tmp)/'extract')

if __name__=='__main__':unittest.main()
