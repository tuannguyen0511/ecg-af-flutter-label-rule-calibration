import tempfile,unittest,types
from pathlib import Path
import numpy as np
from scipy.special import expit
from t12a_guard import *
from t12a_analysis import h3row,score_join,MODELS,COLS,RULE,analyze

class Safety(unittest.TestCase):
    def test_exclusive_receipt(self):
        with tempfile.TemporaryDirectory() as td:
            base=Path(td);out=base/'T12A';report=base/'r.md';h=begin_once(out,report,{'file':'a'*64},b'123\n');self.assertFalse((out/'TEST_OPENED.flag').exists());open_once(out,h);self.assertIn(h,(out/'TEST_OPENED.flag').read_text());self.assertRaises(RuntimeError,begin_once,out,report,{},b'1');self.assertRaises(FileExistsError,open_once,out,h)
    def test_scores_block_even_without_flag(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/'T12A';out.mkdir();(out/'scores_mimic_test_partial.csv').touch();self.assertRaises(RuntimeError,refuse,out,Path(td)/'report')
    def test_tampered_freeze(self):
        with tempfile.TemporaryDirectory() as td:
            b=Path(td);o=b/'o';h=begin_once(o,b/'report',{},b'1');(o/'FREEZE_RECEIPT.txt').write_text('changed');self.assertRaises(RuntimeError,open_once,o,h);self.assertFalse((o/'TEST_OPENED.flag').exists())
    def test_hash_count_and_content(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);(p/'a').write_bytes(b'x');r=p/'receipt';r.write_text('UTC=x\n'+sha(p/'a')+'  a\n');self.assertEqual(len(verify_receipt(p,r,1)),1);self.assertRaises(RuntimeError,verify_receipt,p,r,27);(p/'a').write_bytes(b'z');self.assertRaises(RuntimeError,verify_receipt,p,r,1)
    def test_path_escape(self):
        self.assertRaises(RuntimeError,safe,Path('/tmp'), '../bad')
    def test_scope(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);r=dict(subject_id='10000032',study_id='40689238',waveform_path='files/p1000/p10000032/s40689238/40689238',split='test');q=p/r['waveform_path'];q.parent.mkdir(parents=True);inv={}
            for e in ('.hea','.dat'):
                f=q.with_suffix(e);f.write_bytes(b'a');inv[r['waveform_path']+e]=dict(bytes='1',sha256=sha(f))
            flag=p/'flag';s=WaveScope(p,{r['subject_id']:r},inv,flag);self.assertEqual(s.stem(r),q);self.assertRaises(RuntimeError,s.stem,dict(r,split='calibration'));self.assertRaises(RuntimeError,s.stem,dict(r,waveform_path='other'));self.assertRaises(RuntimeError,s.read,r,None,None)
            flag.touch();s.seen.add(r['subject_id']);self.assertRaises(RuntimeError,s.read,r,None,None)
    def test_join_scope(self):
        m={'a':{'category':'neither'}};r={'record_id':'a','category_v2':'neither','M3_AF_logit':'0','M3_AF_probability':'.5'};self.assertEqual(set(score_join([r],m,['M3'])),{'a'});self.assertRaises(RuntimeError,score_join,[dict(r,record_id='b')],m,['M3']);self.assertRaises(RuntimeError,score_join,[dict(r,M3_AF_probability='.1')],m,['M3'])
    def test_h3_rule_variance(self):
        h=dict(E_cf=.01,V_cf=.0001,CI_low_95=-.01,CI_high_95=.03);v=[.01,.02,.03,.04];r=h3row('M3',.02,v,h,4);self.assertAlmostEqual(r['V_test'],np.var(v,ddof=1));self.assertEqual(r['status'],'CONFIRMED');self.assertEqual(h3row('M3',-.001,v,h,4)['status'],'NOT_CONFIRMED')
    def test_reuse_a5_and_h3_two_runs(self):
        rng=np.random.default_rng(32)
        def fake(prefix,n):
            meta={};scores={}
            for j in range(n):
                rid=f'{prefix}{j:04d}';a=int(j%7==0);l=int(a or j%5==0);category='AF_only' if a else 'AFL_only' if l else 'neither';meta[rid]=dict(y_AF=a,y_ALL=l,category=category);r=dict(record_id=rid,category_v2=category)
                for k in COLS.values():s=float(rng.normal()+a+.3*l);r[k+'_logit']=str(s);r[k+'_probability']=str(expit(s))
                scores[rid]=r
            return meta,scores
        cm,cs=fake('c',650);tm,ts=fake('t',600);h={m:dict(E_cf=.01,V_cf=.0001,CI_low_95=-.01,CI_high_95=.03) for m in MODELS};th={m:0. for m in ('M1','M2','M3')};x=analyze(cm,tm,cs,ts,th,h,B=4,budget=2);y=analyze(cm,tm,cs,ts,th,h,B=4,budget=2);self.assertEqual(x,y);self.assertIn('mimic_primary_endpoint.csv',x);self.assertIn('h3_result.csv',x);self.assertEqual(len(x['h3_result.csv'].splitlines()),7)
if __name__=='__main__':unittest.main()
