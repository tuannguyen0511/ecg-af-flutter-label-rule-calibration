import unittest,tempfile,json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import t10c_stage as t


def fixture():
    c=[];a=[];s=[];n=0
    for role,cat,b,count in [('calibration','AFL_only',1,60),('audit','AFL_only',13,60),('audit','AFL_only',19,60),('calibration','AF_only',5,35),('calibration','neither',10,35),('audit','neither',22,10),('test','AFL_only',1,5)]:
        for _ in range(count):
            n+=1;r=dict(record_id=t.old.PREFIX+f'{b:02d}/{b*10:03d}/JS{n:05d}',batch_1=f'{b:02d}',category_v2=cat);s.append(dict(r,split_a4=role,set_type='audit' if role=='audit' else 'a4_primary'))
            if role=='calibration':c.append(r)
            if role=='audit':a.append(r)
    return c,a,s

def signal():
    x=np.arange(5000)/500
    return np.tile((.15*np.sin(x*2*np.pi)+.06*np.cos(x*12*np.pi))[:,None],(1,12))

class TestStage(unittest.TestCase):
    def test_sample_counts_determinism(self):
        c,a,s=fixture();p,k=t.make_sample(c,a,s);q,l=t.make_sample(c[::-1],a[::-1],s[::-1]);self.assertEqual((p,k),(q,l));self.assertEqual(len(p),200);self.assertEqual(k,dict(zip(t.GROUPS,[60,60,60,35,35])))
    def test_no_test_in_scores(self):
        c,a,s=fixture();c.append(s[-1]);self.assertRaisesRegex(RuntimeError,'SCORE_SCOPE_OVERLAP',t.make_sample,c,a,s)
    def test_no_audit_role_leak(self):
        c,a,s=fixture();s[60]['set_type']='a4_primary';self.assertRaisesRegex(RuntimeError,'ROLE_MISMATCH',t.make_sample,c,a,s)
    def test_guard_before_reader(self):
        rid=fixture()[2][-1]['record_id'];self.assertRaisesRegex(RuntimeError,'UNAUTHORIZED_WAVEFORM',t.read_signal,Path('/no/raw'),rid,{rid},{rid},None)
    def test_header_and_unit_conversion(self):
        rid=fixture()[0][0]['record_id'];a=signal()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/rid;p.parent.mkdir(parents=True);p.with_suffix('.hea').touch();p.with_suffix('.mat').touch()
            w=SimpleNamespace(rdheader=lambda _:SimpleNamespace(file_name=[p.name+'.mat']*12,fs=500,n_sig=12,sig_len=5000),rdrecord=lambda *x,**kw:SimpleNamespace(p_signal=a[:,::-1]*1000,sig_name=t.old.LEADS[::-1],units=['uV']*12))
            z=t.read_signal(root,rid,{rid},set(),w);np.testing.assert_allclose(z,a,rtol=0,atol=1e-16)
            w.rdheader=lambda _:SimpleNamespace(file_name=['../other.mat'],fs=500,n_sig=12,sig_len=5000);w.rdrecord=lambda *x,**kw:self.fail('read after forbidden header');self.assertRaisesRegex(t.RecordError,'HEADER_FILE_SCOPE',t.read_signal,root,rid,{rid},set(),w)
    def test_render_and_determinism(self):
        a=signal();code='ABC234'
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);q=p/'a';q.mkdir();r=p/'b';r.mkdir();g,v=t.render_case(a,code,q);g2,v2=t.render_case(a,code,r);self.assertEqual(g,g2);self.assertEqual(v,v2);self.assertEqual(v['points'],25000);self.assertEqual(v['pulses'],5);self.assertGreaterEqual(g['min_label_trace_clearance_mm'],1)
            for ext in ('.pdf','.png'):self.assertEqual(t.sha(q/(code+ext)),t.sha(r/(code+ext)))
    def test_high_amplitude_block(self):
        a=signal();a[3800,9]=30
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);self.assertRaises(t.hf.LayoutBlocked,t.render_case,a,'ABC234',p);self.assertFalse(list(p.iterdir()))
    def test_case_receipt_resume_and_tamper(self):
        rid=fixture()[0][0]['record_id'];row=dict(code='ABC234',record_id=rid)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);raw=root/'raw';p=raw/rid;p.parent.mkdir(parents=True);p.with_suffix('.hea').touch();p.with_suffix('.mat').touch();out=root/'out';out.mkdir();(out/'staging').mkdir();(out/'work').mkdir()
            w=SimpleNamespace(rdheader=lambda _:SimpleNamespace(file_name=[p.name+'.mat']*12,fs=500,n_sig=12,sig_len=5000),rdrecord=lambda *x,**kw:SimpleNamespace(p_signal=signal(),sig_name=t.old.LEADS,units=['mV']*12))
            a,reused=t.case_run(raw,row,{rid},set(),w,out,'lock');self.assertFalse(reused);self.assertEqual(a['status'],'PASS');b,reused=t.case_run(raw,row,{rid},set(),None,out,'lock');self.assertTrue(reused);self.assertEqual(a,b)
            (out/'staging/ABC234/ABC234.png').write_bytes(b'bad');self.assertRaisesRegex(RuntimeError,'CASE_HASH_MISMATCH',t.case_run,raw,row,{rid},set(),None,out,'lock')
    def test_blocked_case_no_substitution(self):
        rid=fixture()[0][0]['record_id'];row=dict(code='ABC234',record_id=rid)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);raw=root/'raw';p=raw/rid;p.parent.mkdir(parents=True);p.with_suffix('.hea').touch();p.with_suffix('.mat').touch();out=root/'out';out.mkdir();(out/'staging').mkdir();(out/'work').mkdir()
            a=signal();a[3800,9]=30
            w=SimpleNamespace(rdheader=lambda _:SimpleNamespace(file_name=[p.name+'.mat']*12,fs=500,n_sig=12,sig_len=5000),rdrecord=lambda *x,**kw:SimpleNamespace(p_signal=a,sig_name=t.old.LEADS,units=['mV']*12))
            g,reuse=t.case_run(raw,row,{rid},set(),w,out,'lock');self.assertEqual(g['status'],'BLOCKED_LAYOUT');self.assertFalse(reuse);self.assertEqual(set(x.name for x in (out/'staging/ABC234').iterdir()),{'geometry.json','receipt.json'})
            g2,reuse=t.case_run(raw,row,{rid},set(),None,out,'lock');self.assertTrue(reuse);self.assertEqual(g,g2)
    def test_immutable_lock(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'key.csv';t.write_once(p,b'original');t.write_once(p,b'original');self.assertRaisesRegex(RuntimeError,'IMMUTABLE_CONFLICT',t.write_once,p,b'changed')
if __name__=='__main__':unittest.main()
