import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from t06_tables import format_source,tex_escape,FROZEN_T05_FILES,copy_formatted

class Tables(unittest.TestCase):
    def test_format_fixed(self):
        self.assertEqual(format_source('0.1234567','brier'),'0.1235')
        self.assertEqual(format_source('0.1234567','AUROC'),'0.123')
        self.assertEqual(format_source('2.37912','test_cal_slope'),'2.38')
        self.assertEqual(format_source('100000','N'),'100000')
        self.assertEqual(format_source('NA','brier'),'NA')
        self.assertEqual(format_source('01','batch_1'),'01')
    def test_t05_score_is_not_allowed(self):
        self.assertNotIn('scores_lsas_test.csv',FROZEN_T05_FILES)
        self.assertIn('primary_endpoint.csv',FROZEN_T05_FILES)
    def test_preserve_source_presentation(self):
        r=[{'model':'M1','metric':'AUROC','value':'0.947612','ci_low':'0.81329','ci_high':'0.97021'},
           {'model':'M2','metric':'Brier','value':'0.112345','ci_low':'0.101225','ci_high':'0.14535'}]
        cooked=copy_formatted(r,list(r[0]))
        self.assertEqual(cooked[0]['value'],'0.948')
        self.assertEqual(cooked[1]['value'],'0.1123')
        self.assertEqual(cooked[0]['ci_low'],'0.813')
        self.assertEqual(cooked[1]['ci_low'],'0.1012')
    def test_tex_escape(self):
        self.assertEqual(tex_escape('A_B & C'),r'A\_B \& C')

if __name__=='__main__':unittest.main()
