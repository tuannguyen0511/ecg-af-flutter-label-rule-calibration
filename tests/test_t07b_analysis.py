import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from t07b_analysis import duplicate_sets,eligibility_summary,durations,qc_summary

class AnalysisTests(unittest.TestCase):
 def fixture(self):
  return [{'dataset':'SPH','record_id':'A00001','patient_id':'P1','age_group':'age_ge_18','af':'1','afl':'0','fs_hz':'500','duration_s':'10.00000000'},
          {'dataset':'SPH','record_id':'A00002','patient_id':'P2','age_group':'age_ge_18','af':'0','afl':'1','fs_hz':'500','duration_s':'9.00000000'},
          {'dataset':'CinC_georgia','record_id':'georgia:1','patient_id':'','age_group':'age_ge_18','af':'0','afl':'1','fs_hz':'500','duration_s':'10.00000000'}]
 def test_cross_duplicate_priority(self):
  qc=[{'record_id':'A00001','sha256_t01_digital':'abc','sha256_raw_array_v1':'raw1'},
      {'record_id':'A00002','sha256_t01_digital':'','sha256_raw_array_v1':'raw2'}]
  cin=[{'dataset':'CinC_georgia','record_id':'georgia:1','signal_sha256':'abc'}]
  prior=[{'dataset':'ptbxl','record_id':'11','sha256':'abc'}]
  rows,bad,stats=duplicate_sets(qc,cin,prior)
  self.assertIn(('SPH','A00001'),bad)
  self.assertIn(('CinC_georgia','georgia:1'),bad)
  self.assertNotIn(('SPH','A00002'),bad)
  self.assertEqual(stats['sph_matches_to_T01'],1)
 def test_float_raw_only_within_sph(self):
  qc=[{'record_id':k,'sha256_t01_digital':'','sha256_raw_array_v1':'same'} for k in ['A00002','A00001']]
  rows,bad,stats=duplicate_sets(qc,[],[{'sha256':'same','record_id':'prior'}])
  self.assertEqual(bad,{('SPH','A00002')})
  self.assertEqual(stats['sph_matches_to_T01'],0)
 def test_eligibility_patient_missing(self):
  rows=self.fixture();el,keep=eligibility_summary(rows,set())
  self.assertEqual(el[0]['N_eligible_persons'],2)
  self.assertEqual(el[0]['AFL_positive_persons'],1)
  self.assertEqual(el[1]['N_eligible_persons'],'NOT_AVAILABLE_NO_COMPLETE_PATIENT_IDS')
 def test_duration_10s_and_eligibility(self):
  rows=self.fixture();eligible,keep=eligibility_summary(rows,set())
  dur=durations(rows[:2],rows[2:],keep)
  self.assertEqual(sum(int(x['n_native_ge_10s']) for x in dur),2)
  self.assertEqual(sum(int(x['n_eligible_ge_10s_AFL']) for x in dur),1)
 def test_no_qc_based_exclusion(self):
  rows=self.fixture();eligible,keep=eligibility_summary(rows,set())
  self.assertEqual(eligible[0]['readable_filter'],'NO_QC_BASED_EXCLUSION')
 def test_qc_count_summary(self):
  q=[{'qc_status':'OK','any_nan':0,'flat_lead_count_t03':1,'clipping_lead_count_t03':0,'lead_order_matches_ptb':'NOT_DOCUMENTED','unit_status':'UNITS_NOT_DOCUMENTED','sha256_t01_digital':''},
     {'qc_status':'ERROR'}]
  s=qc_summary(q)[0];self.assertEqual((s['readable'],s['unreadable']),(1,1))

if __name__=='__main__':unittest.main()
