import sys,unittest,tempfile,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from t07b_mimic import normalized_time,run_selection

class MimicTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
  self.root=Path(self.tmp.name)/'NCHU_5090_A03'
  for d in ('logs','outputs/T07'):(self.root/d).mkdir(parents=True,exist_ok=True)
  self.raw=Path(self.tmp.name)/'Shared_Data/raw';self.raw.mkdir(parents=True)
 def write(self,fn,cols,rows):
  with (self.raw/fn).open('w',newline='',encoding='utf-8') as f:
   w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
 def test_timestamp(self):
  self.assertEqual(normalized_time('2020-01-01 12:00:00'),'2020-01-01T12:00:00.000000')
  self.assertEqual(normalized_time('nonsense'),'')
 def test_small_selection_tie_and_missing_time(self):
  self.write('record_list.csv',['study_id','subject_id','path'],[
   {'study_id':k,'subject_id':pid,'path':f'files/p1000/p{pid}/s{k}/{k}'}
   for pid,k in [('10000001','100'),('10000001','200'),('10000001','150'),('10000002','300')]])
  self.write('machine_measurements.csv',['study_id','subject_id','ecg_time'],[
   {'study_id':k,'subject_id':pid,'ecg_time':ts} for pid,k,ts in [
    ('10000001','100','2020-01-02 10:00:00'),('10000001','200','2020-01-01 10:00:00'),
    ('10000001','150','2020-01-01 10:00:00'),('10000002','300','')]])
  self.write('SHA256SUMS.txt',['dummy'],[])
  labels=[{'record_id':k,'patient_id':pid,'af':a,'afl':b,'category':cat,'unreadable':0} for pid,k,a,b,cat in [
   ('10000001','100',1,0,'AF_only'),('10000001','200',0,1,'AFL_only'),
   ('10000001','150',1,1,'both'),('10000002','300',0,0,'neither')]]
  with (self.root/'outputs/T07/labels_mimic_iv_ecg.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=labels[0]);w.writeheader();w.writerows(labels)
  source=[{'name':s,'rel':s} for s in ('record_list.csv','machine_measurements.csv','SHA256SUMS.txt')]
  picked,summary=run_selection(self.root,self.raw,source)
  self.assertEqual(len(picked),2)
  self.assertEqual(picked[0]['selected_study_id'],'150')
  self.assertEqual(picked[1]['selection_status'],'ALL_TIMES_MISSING_STUDY_ID_FALLBACK')
  self.assertEqual((summary[0]['both'],summary[0]['neither']),(1,1))
  self.assertEqual(summary[0]['selected_waveform_total_bytes'],'NOT_AVAILABLE')

if __name__=='__main__':unittest.main()
