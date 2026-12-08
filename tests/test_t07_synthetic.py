"""Synthetic cohort signals and byte-identical manifest; no real datasets or test files."""
import csv,hashlib,io,sys,tempfile,tarfile,unittest
from pathlib import Path
import numpy as np
from scipy.io import savemat
import h5py
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from t07_common import raw_signal_digest,manifest_outputs,read_csv
from t07_analysis import compute_statistics,duplicate_audit,eligibility
from t07_labels import scan_sph,scan_cinc,base_row
from t07_run import create_blobs,report_blob

class SyntheticCohorts(unittest.TestCase):
 def test_t01_hash_exact_reference(self):
  x=np.arange(120,dtype=np.int16).reshape((10,12))
  h=hashlib.sha256();h.update(b'A03-T01-RAW-DIGITAL-V1\x00');h.update(np.asarray(x.shape,dtype='<u8').tobytes());h.update(x.astype('<i8').tobytes())
  self.assertEqual(raw_signal_digest(x),h.hexdigest())
 def test_sph_h5_tar(self):
  with tempfile.TemporaryDirectory() as tmp:
   raw=Path(tmp)
   dir=raw/'SPH_figshare_5779802_v1/777';dir.mkdir(parents=True)
   (dir/'metadata.csv').write_text('ECG_ID,Patient_ID,AHA_Code,Age,Sex\nA00001,P1,50;51,25,M\n')
   (dir/'code.csv').write_text('Code,Description\n50,Atrial fibrillation\n51,Atrial flutter\n')
   tmpfile=raw/'A00001.h5'
   with h5py.File(tmpfile,'w') as f:f.create_dataset('ecg',data=np.arange(120,dtype=np.int16).reshape((12,10)))
   with tarfile.open(dir/'records.tar.gz','w:gz') as archive:archive.add(tmpfile,arcname='records/A00001.h5')
   files=[{'name':name,'rel':'SPH_figshare_5779802_v1/777/'+name} for name in ('metadata.csv','code.csv','records.tar.gz')]
   rows,codes=scan_sph(raw,files)
   self.assertEqual((len(rows),rows[0]['category'],rows[0]['age_group']), (1,'both','age_ge_18'))
   self.assertEqual(rows[0]['signal_sha256'],raw_signal_digest(np.arange(120,dtype=np.int16).reshape((12,10)).T))
   self.assertEqual(len(codes),2)
 def test_cinc_mat_signal(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp)/'CinC2021_v1.0.3/training/georgia/g1';root.mkdir(parents=True)
   (root/'E00001.hea').write_text('E00001 12 500 10\n#Age: 60\n#Sex: Female\n#Dx: 164890007\n')
   x=np.arange(120,dtype=np.int16).reshape(12,10)
   savemat(root/'E00001.mat',{'val':x},format='4')
   files=[{'rel':'CinC2021_v1.0.3/training/georgia/g1/E00001.'+ext} for ext in ('hea','mat')]
   rows=scan_cinc(Path(tmp),files)
   self.assertEqual((len(rows),rows[0]['category'],rows[0]['age_group']), (1,'AFL_only','age_ge_18'))
   self.assertEqual(rows[0]['signal_sha256'],raw_signal_digest(x.T))
 def test_counts_and_duplicates(self):
  r1=base_row('SPH','A00001','P1',True,False,True,age=55,sha='a'*64)
  r2=base_row('SPH','A00002','P1',False,True,True,age=56,sha='a'*64)
  r3=base_row('MIMIC_IV_ECG','10','P2',False,False,False,age='',hashstat='NOT_ASSESSABLE_NO_WAVEFORMS')
  data=[r1,r2,r3];summaries,*_=compute_statistics(data)
  self.assertEqual(sum(int(s['N_records']) for s in summaries),3)
  dupl, matched,within,stat=duplicate_audit(data,[{'sha256':'a'*64,'dataset':'PTB-XL','record_id':'old1','variant':'500'}])
  self.assertEqual(len(matched),2)
  self.assertEqual(len(within),1)
  self.assertEqual(eligibility(data,matched,within)[0]['N_eligible_persons'],0)
 def test_full_output_schema_creation_without_network(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp); p=root/'outputs/T01'; p.mkdir(parents=True)
   (p/'raw_signal_sha256.csv').write_text('record_id,dataset,sha256,variant\n',encoding='utf-8')
   r=base_row('SPH','A00001','P1',True,False,True,age=33,sha='f'*64)
   discoveries={'SPH':{'source_url':'https://doi.org/10.6084/m9.figshare.c.5779802.v1',
       'files':[{'group':'SPH','size':1,'rel':'SPH_figshare_5779802_v1/x/code.csv'}],
       'licenses':[{'article_id':1,'license_verbatim':'CC BY 4.0','item_page':'https://figshare.com'}]}}
   items=[{'group':'SPH','rel':'SPH_figshare_5779802_v1/x/code.csv','url':'https://ndownloader.figshare.com/files/1',
       'size_bytes':1,'sha256':'a'*64,'md5':'','source_sha_is_official':False}]
   blobs,sums,dup=create_blobs([r],[],items,discoveries,{'SPH':1234},0,root)
   self.assertTrue({'cohort_summary.csv','metadata_distributions.csv','patient_summary.csv',
       'batch_site_semantics.csv','exact_duplicate_groups.csv','eligibility_counts.csv',
       'download_checksums.csv','source_sizes.csv','source_discovery.json'} <= set(blobs))
   report=report_blob(sums,dup,{'T01':'verified'},discoveries,blobs)
   self.assertIn(b'Neutral technical report',report)
 def test_deterministic_manifest_reuse(self):
  with tempfile.TemporaryDirectory() as tmp:
   out=Path(tmp)/'T07';blobs={'labels.csv':b'id\n1\n','source_discovery.json':b'{}\n'}
   manifest_outputs(out,blobs);a=(out/'MANIFEST.sha256').read_bytes()
   manifest_outputs(out,blobs,verify_only=True);self.assertEqual((out/'MANIFEST.sha256').read_bytes(),a)
   with self.assertRaisesRegex(RuntimeError,'OUTPUT_CONFLICT'):
    manifest_outputs(out,{'labels.csv':b'id\n2\n','source_discovery.json':b'{}\n'},verify_only=True)

if __name__=='__main__':unittest.main()
