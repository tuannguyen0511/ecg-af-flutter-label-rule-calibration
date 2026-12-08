import unittest,tempfile,sys,json,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import t10cr1_render as r
import t10cr1_main as m
import t10c_stage as s

class R1(unittest.TestCase):
    def signal(self):
        t=np.arange(5000)/500;return np.tile((.15*np.sin(t*2*np.pi)+.06*np.cos(t*12*np.pi))[:,None],(1,12))
    def test_unchanged_segments(self):
        a=self.signal();rr=r.segments(a);med=np.median(a,axis=0)
        for i,row in enumerate(rr):
            for j,(l,x,y) in enumerate(row):
                lo=j*1250 if i<3 else 0;hi=lo+(1250 if i<3 else 5000);np.testing.assert_array_equal(y,10*(a[lo:hi,r.old.LEADS.index(l)]-med[r.old.LEADS.index(l)]));np.testing.assert_array_equal(x,25+np.arange(lo,hi)/20)
    def test_v6_finite_only(self):
        a=self.signal();a[352:457,11]=np.nan;rr=r.segments(a,True);np.testing.assert_array_equal(rr[2][3][2],10*(a[3750:,11]-np.nanmedian(a[:,11])));self.assertRaises(RuntimeError,r.segments,a);a[4000,11]=np.nan;self.assertRaisesRegex(RuntimeError,'V6_DISPLAY_NONFINITE',r.segments,a,True)
    def test_other_lead_nonfinite(self):
        a=self.signal();a[0,0]=np.nan;self.assertRaisesRegex(RuntimeError,'OTHER_NONFINITE',r.segments,a,True)
    def test_compact_and_tall_determinism(self):
        a=self.signal();a[3800,9]=5.;a[3800,10]=4.;a[2600,8]=3.;a[1000,1]=2.;rr=r.segments(a)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);v=r.render(rr,'ABC234',p/'a',True);v2=r.render(rr,'ABC234',p/'b',True);self.assertEqual(v,v2);self.assertEqual(v['mode'],'single');self.assertEqual(v['screen_vector']['points'],25000);self.assertEqual({x.name:s.sha(x) for x in (p/'a').iterdir()},{x.name:s.sha(x) for x in (p/'b').iterdir()})
    def test_large_five_page(self):
        a=np.zeros((5000,12));
        # Distinct row extremes; sum > 500 mm, each row fits A4.
        for j,k in [(0,100),(4,1400),(8,2600),(1,4000),(6,1000)]:a[k,j]=10.;a[k+1,j]=-2.
        rr=r.segments(a);self.assertGreater(r.need(r.blocks(rr,False)),500)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);v=r.render(rr,'XYZ234',p/'a',False);v2=r.render(rr,'XYZ234',p/'b',False);self.assertEqual(v,v2);self.assertEqual(v['mode'],'tall');self.assertEqual(v['print_pages'],5);self.assertEqual(v['print_vector']['points'],25000);self.assertEqual(v['print_vector']['pulses'],5);self.assertEqual({x.name:s.sha(x) for x in (p/'a').iterdir()},{x.name:s.sha(x) for x in (p/'b').iterdir()})
    def test_unfit_row_fails_closed(self):
        a=self.signal();a[3800,9]=30;self.assertRaisesRegex(RuntimeError,'SINGLE_ROW_TOO_TALL',r.partitions,r.blocks(r.segments(a),False))
    def test_priority_locked_order(self):
        rows=[];k=0
        for i in range(50):
            for g,n in zip(s.GROUPS,s.COUNTS):
                if i<n:k+=1;rows.append(dict(code=f'X{k:05d}',group=g))
        a,b=m.priority(rows);self.assertEqual((len(a),len(b)),(75,125));self.assertEqual([z['reading_order'] for z in a],list(range(1,76)));self.assertEqual(set(z['code'] for z in a)&set(z['code'] for z in b),set());self.assertEqual(set(a[0]),set(m.COLS))
    def test_release_gate(self):
        self.assertRaisesRegex(RuntimeError,'RELEASE_GATE',m.build_release,Path('/no'),Path('/no'),[],[])
    def test_guard(self):
        self.assertRaisesRegex(RuntimeError,'UNAUTHORIZED_WAVEFORM',m.finite_v6,Path('/no'),'bad',{'bad'},{'bad'},None,{},Path('/no'))
    def test_missing_v6_diagnostic(self):
        a=self.signal();a[352:457,11]=np.nan;dv=np.nan_to_num(a,nan=0)*1000;dv=dv.astype(int);dv[352:457,11]=-32768
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);rid=r.old.PREFIX+'01/010/JS00001';f=p/rid;f.parent.mkdir(parents=True);f.with_suffix('.hea').touch();f.with_suffix('.mat').touch();diag={'files':{e:{'sha256':s.sha(f.with_suffix(e))} for e in ('.hea','.mat')}}
            h=SimpleNamespace(file_name=[f.name+'.mat']*12,fs=500,sig_len=5000,n_sig=12,fmt=['16']*12,adc_gain=[1000]*12,baseline=[0]*12,units=['mV']*12,sig_name=r.old.LEADS);w=SimpleNamespace(rdheader=lambda _:h,rdrecord=lambda *x,physical:SimpleNamespace(p_signal=a,d_signal=dv,sig_name=r.old.LEADS,units=h.units));z,d=m.finite_v6(p,rid,{rid},set(),w,diag,p/'diagnostic.json');self.assertEqual(d['sentinel_count'],105);self.assertTrue(d['display_v6_fully_finite']);np.testing.assert_array_equal(z,a);a[4000,11]=np.nan;z,d=m.finite_v6(p,rid,{rid},set(),w,diag,p/'blocked.json');self.assertIsNone(z)
    def test_raster_tamper(self):
        a=self.signal()
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);r.render(r.segments(a),'ABC234',p/'a',True);from PIL import Image
            f=p/'a/ABC234.png';im=Image.open(f);sz=im.size;im.close();from PIL.PngImagePlugin import PngInfo
            info=PngInfo();info.add_text('Software','ECG renderer');Image.new('RGB',sz,'white').save(f,dpi=(300,300),pnginfo=info);self.assertRaisesRegex(RuntimeError,'EMPTY_RASTER',r.raster_check,f,p/'a/ABC234.pdf')
if __name__=='__main__':unittest.main()
