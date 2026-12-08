import csv, tempfile, unittest
from pathlib import Path
import numpy as np
from t11d_scope import source_stem,read_wave,refuse_existing,begin_once
from t11d_metrics import metrics,patient_groups,draw,analyze
from t11d_run import reference_rows,member

class Safety(unittest.TestCase):
    def test_reject_existing_output(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);o=p/'T11D';r=p/'report.md';refuse_existing(o,r);o.mkdir();(o/'m3cpsc_internal_test.csv').touch()
            with self.assertRaisesRegex(RuntimeError,'OUTPUT_OR_OPEN_RECEIPT_EXISTS'):refuse_existing(o,r)
    def test_once_receipt_blocks_partial_run(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);o=p/'T11D';r=p/'report.md';begin_once(o,r,{'target_test_opened':False})
            self.assertTrue((o/'SOURCE_TEST_OPENED.json').exists())
            with self.assertRaisesRegex(RuntimeError,'OUTPUT_OR_OPEN_RECEIPT_EXISTS'):begin_once(o,r,{})
    def test_all_target_names_blocked_before_reader(self):
        for s in ('MIMIC','LSAS','SPH','GEORGIA'):
            with self.assertRaisesRegex(RuntimeError,'UNAUTHORIZED_SOURCE_ID'):read_wave(Path('never-read'),{'source':s,'record_id':'1','split':'test'},{(s,'1')},None,None)
    def test_source_wrong_id_or_split(self):
        with self.assertRaisesRegex(RuntimeError,'UNAUTHORIZED_SOURCE_ID'):source_stem(Path('never-read'),{'source':'PTBXL','record_id':'1','split':'fold10','fold':10},set())
        with self.assertRaisesRegex(RuntimeError,'PTB_SPLIT'):source_stem(Path('never-read'),{'source':'PTBXL','record_id':'1','split':'val','fold':9},{('PTBXL','1')})
        with self.assertRaisesRegex(RuntimeError,'CPSC_SPLIT'):source_stem(Path('never-read'),{'source':'CPSC','record_id':'A1','split':'train'},{('CPSC','A1')})
    def test_reject_georgia_path_even_with_cpsc_id(self):
        with self.assertRaisesRegex(RuntimeError,'CPSC_PATH_SCHEMA'):source_stem(Path('never-read'),{'source':'CPSC','record_id':'A1','split':'internal_test','source_folder':'training/georgia'},{('CPSC','A1')})
    def test_ptb_path_id_mismatch(self):
        with self.assertRaisesRegex(RuntimeError,'PTB_PATH_SCHEMA'):source_stem(Path('never-read'),{'source':'PTBXL','record_id':'1','split':'fold10','fold':10,'filename_hr':'records500/00000/00002_hr'},{('PTBXL','1')})
    def test_patient_draw_keeps_whole_clusters(self):
        g=patient_groups(['a','a','b','c','c','c']);ix=draw(np.random.default_rng(17),6,g);counts=np.bincount(ix,minlength=6);self.assertEqual(counts[0],counts[1]);self.assertEqual(counts[3],counts[4]);self.assertEqual(counts[4],counts[5]);self.assertEqual(counts[0]+counts[2]+counts[3],3)
    def test_metrics_and_threshold(self):
        y=np.array([[0,0],[0,1],[1,0],[1,1]]);z=np.array([[-2,0],[-1,0],[1,0],[2,0]],float);v=metrics(y,z,'CPSC',0.);self.assertEqual(v['AUROC_AF'],1.);self.assertEqual(v['AUPRC_AF'],1.);self.assertEqual(v['Sensitivity_AF'],1.);self.assertEqual(v['Specificity_AF'],1.);self.assertTrue(0<v['Brier_AF']<.1)
    def test_bootstrap_deterministic(self):
        rng=np.random.default_rng(42);n=120;y=rng.integers(0,2,(n,2));z=rng.normal(size=(n,2))+.5*y;ids=[str(i//2) for i in range(n)]
        for s,p,t in [('CPSC',None,-1.8853788375854492),('PTBXL',ids,None)]:
            a=analyze(y,{'model':z},s,p,t,B=20,seed=9);b=analyze(y,{'model':z},s,p,t,B=20,seed=9);self.assertEqual(a,b);self.assertTrue(all(r['bootstrap_valid']==20 for r in a))
    def test_reference_filter(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'ref.csv';p.write_text('model,fold,AUROC\nM3,9,0.8\nM3,10,0.9\nM2,10,0.7\n');self.assertEqual(reference_rows(p),[{'model':'M3','fold':'10','AUROC':'0.9'}])
    def test_receipt_checks_only_requested_source_file(self):
        import hashlib
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'x';p.mkdir();(p/'source.csv').write_bytes(b'abc');h=hashlib.sha256(b'abc').hexdigest();(p/'MANIFEST.sha256').write_text(h+'  source.csv\n'+'0'*64+'  absent_target.csv\n');self.assertEqual(member(root,'x/MANIFEST.sha256','x/source.csv'),h)
    def test_port_parameter_counts(self):
        from t11c_arch import new_model,independent_counts
        for name,n in [('M4',474370),('M5',440066)]:self.assertEqual(sum(p.numel() for p in new_model(name).parameters()),n);self.assertEqual(independent_counts()[name],n)

if __name__=='__main__':unittest.main()
