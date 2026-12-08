"""Synthetic tests. No downloaded ECG data or real waveform access."""
import os,sys,unittest,tempfile,hashlib,json,types
from pathlib import Path
from unittest.mock import patch
import numpy as np
import t11a_core as c
from t11a_pipeline import calibration_waveform, get_pipeline
from t11a_preflight import ambiguous_ids,prior_hashes,registry_row
from t11a_run import make_lock,locked_rows,digital_inventory,register,HASH_FIELDS

class T11Safety(unittest.TestCase):
    def test_split_determinism_and_exact_floors(self):
        rows=[dict(subject_id=str(100+i),category=cat) for i,cat in enumerate(['AF_only']*5+['AFL_only']*7+['neither']*9)]
        a=c.split_rows(rows);b=c.split_rows(rows[::-1]);self.assertEqual(a,b)
        for cat,n in zip(c.CATS,(5,7,9)):
            r=[x for x in a if x['category']==cat];ids=sorted((x['subject_id'] for x in r),key=lambda x:hashlib.sha256((c.SALT+x).encode()).hexdigest())
            self.assertEqual({x['subject_id'] for x in r if x['split']=='calibration'},set(ids[:n//2]))
    def test_no_test_score_or_scope(self):
        with self.assertRaisesRegex(RuntimeError,'SCORE_SCOPE'):c.score_check([{'record_id':'T'}],{'C'},{'T'})
        with self.assertRaisesRegex(RuntimeError,'SCORE_SCOPE'):c.score_check([{'record_id':'C'},{'record_id':'C'}],{'C'},{'T'})
        c.score_check([{'record_id':'C'}],{'C'},{'T'})
    def test_waveform_scope_and_float32(self):
        with tempfile.TemporaryDirectory() as td:
            raw=Path(td);rel='files/p1000/p10000001/s40000001/40000001';r=dict(record_id='C',split='calibration',waveform_path=rel)
            calls=[];p=types.SimpleNamespace(scope_guard=c.scope,float32_first=lambda x:np.asarray(x,dtype=np.float32))
            def rdheader(path):calls.append(('header',path));return types.SimpleNamespace(file_name=['40000001.dat']*12)
            def rdrecord(path,physical,**kwargs):
                calls.append(('record',physical));return types.SimpleNamespace(fs=500,n_sig=12,sig_len=5000,d_signal=np.zeros((5000,12),dtype=np.int64),adc_gain=[1000]*12,sig_name=list(range(12)),p_signal=np.ones((5000,12),dtype=np.float64),units=['uV']*6+['mV']*6)
            wf=types.SimpleNamespace(rdheader=rdheader,rdrecord=rdrecord)
            kw=dict(raw=raw,allcal={'C'},alltest={'T'},allowed_rows={'C':r},hashes={'C':{'digital_hash':'abc'}},pipeline=p,wfdb=wf,checked_lead_order=lambda x:list(range(12)),canonical_digital_hash=lambda x:'abc')
            with self.assertRaisesRegex(RuntimeError,'TEST_WAVEFORM_BLOCKED'):
                calibration_waveform(dict(r,record_id='T',split='test'),'MIMIC',raw,{'T'},set(),**kw)
            self.assertEqual(calls,[])
            with self.assertRaisesRegex(RuntimeError,'LOCKED_PATH_MISMATCH'):
                calibration_waveform(dict(r,waveform_path='bad'),'MIMIC',raw,{'C'},{'T'},**kw)
            self.assertEqual(calls,[])
            x=calibration_waveform(r,'MIMIC',raw,{'C'},{'T'},**kw)
            self.assertEqual(x.dtype,np.float32);self.assertEqual(x.shape,(5000,12));self.assertTrue(np.allclose(x[:,:6],0.001));self.assertTrue(np.allclose(x[:,6:],1));self.assertEqual(len(calls),3)
    def test_checksum_failure_redownload_once(self):
        with tempfile.TemporaryDirectory() as td:
            raw=Path(td);rel='files/p1000/p10000001/s40000001/40000001.dat';good=b'GOOD';h=hashlib.sha256(good).hexdigest();args=dict(path=rel,sha256=h,bytes=4)
            calls=[]
            def fake(a):
                calls.append(a);Path(a[a.index('--output')+1]).write_bytes(b'BAD!' if len(calls)==1 else good);return types.SimpleNamespace(returncode=0)
            with patch.object(c,'curl',fake):res=c.fetch(raw,args)
            self.assertEqual(res['status'],'DOWNLOADED_VERIFIED');self.assertEqual(len(calls),2);self.assertEqual((raw/rel).read_bytes(),good)
            self.assertEqual(c.fetch(raw,args)['status'],'EXISTING_VERIFIED')
            (raw/rel).write_bytes(b'OLD!');calls.clear()
            def bad(a):calls.append(a);Path(a[a.index('--output')+1]).write_bytes(b'BAD!');return types.SimpleNamespace(returncode=0)
            with patch.object(c,'curl',bad):res=c.fetch(raw,args)
            self.assertEqual(res['status'],'FAILED');self.assertEqual(len(calls),2);self.assertEqual((raw/rel).read_bytes(),b'OLD!')
    def test_transport_partial_resume_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            raw=Path(td);rel='files/p1000/p10000001/s40000001/40000001.dat';good=b'GOOD';h=hashlib.sha256(good).hexdigest();args=dict(path=rel,sha256=h,bytes=4)
            def fake(a):Path(a[a.index('--output')+1]).write_bytes(b'GO');return types.SimpleNamespace(returncode=18)
            with patch.object(c,'curl',fake):res=c.fetch(raw,args)
            self.assertEqual(res['status'],'FAILED');self.assertEqual((raw/(rel+'.t11a_part')).read_bytes(),b'GO');self.assertFalse((raw/rel).exists())
    def test_head_final_length(self):
        r=types.SimpleNamespace(returncode=0,stdout='HTTP/1.1 302 Found\nContent-Length: 0\n\nHTTP/2 200 OK\nContent-Length: 120000\n',stderr='')
        with patch.object(c,'curl',return_value=r):self.assertEqual(c.head(('x','a'))['bytes'],120000)
        r.stdout='HTTP/2 200 OK\n';
        with patch.object(c,'curl',return_value=r):
            with self.assertRaisesRegex(RuntimeError,'HEAD_LENGTH'):c.head(('x','a'))
    def test_inventory_and_path_guard(self):
        with tempfile.TemporaryDirectory() as td:
            raw=Path(td);r={'subject_id':'10000001','selected_study_id':'40000001','waveform_path':'files/p1000/p10000001/s40000001/40000001'}
            sums={r['waveform_path']+'.'+e:'a'*64 for e in ('hea','dat')}
            self.assertEqual(len(c.inventory([r],raw,sums)),2)
            with self.assertRaisesRegex(RuntimeError,'MISSING_OR_DUPLICATE_CHECKSUM'):c.inventory([r],raw,{})
            with self.assertRaisesRegex(RuntimeError,'UNSAFE_REL'):c.safe(raw,'../outside.dat')
    def test_duplicate_all_members(self):
        rows=[dict(subject_id='1',digital_hash='a'),dict(subject_id='2',digital_hash='a'),dict(subject_id='3',digital_hash='b'),dict(subject_id='4',digital_hash='c')]
        self.assertEqual(c.duplicate_ids(rows,{'b'}),{'1','2','3'})
    def test_frozen_hash_and_ambiguous_schema(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for t,col in [('T01','signal_sha256'),('T07','signal_sha256'),('T07b','sha256_raw_array_v1')]:
                p=root/'outputs'/t;p.mkdir(parents=True);f=p/'signals.csv';c.write(f,[dict(record_id='1',**{col:'a'*64 if t!='T07b' else 'b'*64})]);files=[f]
                if t=='T07':
                    g=p/'labels_mimic.csv';c.write(g,[dict(study_id=str(i),ambiguous_token=1) for i in range(6)]);files.append(g)
                (p/'MANIFEST.sha256').write_text(''.join(f'{c.sha(x)}  {x.name}\n' for x in files))
            d,r,s=prior_hashes(root);self.assertEqual(d,{'a'*64});self.assertEqual(r,{'b'*64});self.assertEqual(len(s),3);self.assertEqual(ambiguous_ids(root),set(map(str,range(6))))
    def test_registry_append_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'DATA_SOURCE_REGISTRY.md';old=b'| Dataset | Version | License | Status | Notes |\n|---|---|---|---|---|\n| Other | 1 | X | Existing | Keep |\n';p.write_bytes(old)
            register(p,120000);new=p.read_bytes();self.assertTrue(new.startswith(old));self.assertEqual(new.count(b'T11A'),2);register(p,120000);self.assertEqual(p.read_bytes(),new)
    def test_registry_table_with_trailing_sections(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'DATA_SOURCE_REGISTRY.md'
            for eol in (b'\n',b'\r\n'):
                prefix=b'\xef\xbb\xbf'+eol.join([b'# Registry',b'| Dataset | Version | License | Status | Notes |',b'|---|---|---|---|---|',b'| Other | 1 | X | Existing | Keep |',b''])
                suffix=eol.join([b'',b'## Other project notes',b'Keep exactly.',b'| A | B |',b'|---|---|',b'| 1 | 2 |'])
                old=prefix+suffix;p.write_bytes(old)
                row=registry_row(p,120000).encode();register(p,120000)
                self.assertEqual(p.read_bytes(),prefix+row+eol+suffix)
                register(p,120000);self.assertEqual(p.read_bytes(),prefix+row+eol+suffix)
    def test_registry_vietnamese_headers(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'DATA_SOURCE_REGISTRY.md'
            old=('| Dataset | Phiên bản | Thư mục raw | Giấy phép | Trạng thái | Ghi chú | Dung lượng (GB) |\n|---|---|---|---|---|---|---|\n| Other | 1 | raw/other | X | Existing | Keep | 1 |\n\n## Tail\nKeep.\n').encode('utf-8')
            p.write_bytes(old);row=registry_row(p,120000)
            self.assertIn('raw/MIMIC_IV_ECG_v1.0',row);self.assertIn('ODbL 1.0',row);self.assertIn('0.000120 GB',row)
            register(p,120000);self.assertEqual(p.read_bytes().replace((row+'\n').encode(),b'',1),old)
            register(p,120000);self.assertEqual(p.read_bytes().count(row.encode()),1)
    def test_registry_actual_pc_header(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'DATA_SOURCE_REGISTRY.md'
            old=('| Thư mục `raw/` | Dataset | Phiên bản | License | Nguồn | Dùng bởi | Trạng thái |\n|---|---|---|---|---|---|---|\n| other | Other | 1 | X | Y | P | Existing |\n\n## Tail\nKeep.\n').encode('utf-8')
            p.write_bytes(old);row=registry_row(p,120000)
            self.assertEqual(row.strip('|').split(' | ')[5].strip(),'NCHU_5090_A03')
            self.assertIn('ODbL 1.0',row);self.assertIn('SHA-256 verified',row)
            register(p,120000);self.assertEqual(p.read_bytes().replace((row+'\n').encode(),b'',1),old)
            register(p,120000);self.assertEqual(p.read_bytes().count(row.encode()),1)
    def test_registry_unknown_header_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'DATA_SOURCE_REGISTRY.md';old='| Dataset | Không rõ |\n|---|---|\n'.encode();p.write_bytes(old)
            with self.assertRaisesRegex(RuntimeError,'ALL_HEADERS'):register(p,1)
            self.assertEqual(p.read_bytes(),old)
    def test_registry_ambiguous_table_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'DATA_SOURCE_REGISTRY.md';old=b'| Dataset | Status |\n|---|---|\n| X | Y |\n\n| Dataset | Status |\n|---|---|\n| A | B |\n';p.write_bytes(old)
            with self.assertRaisesRegex(RuntimeError,'REGISTRY_TABLE_SCHEMA_UNRESOLVED'):register(p,1)
            self.assertEqual(p.read_bytes(),old)
    def test_cohort_lock_and_no_rehash(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);rows=[];hashes=[]
            for i,cat in enumerate(['AF_only']*4+['AFL_only']*4+['neither']*4):
                sid=str(100+i);study=str(400+i);rel=f'files/p1000/p{sid}/s{study}/{study}';rows.append(dict(subject_id=sid,selected_study_id=study,waveform_path=rel,category=cat,af=int(cat=='AF_only'),afl=int(cat=='AFL_only'),machine_label_unreadable=0));hashes.append(dict(subject_id=sid,study_id=study,waveform_path=rel,readable=1,n_leads=12,fs_hz=500,n_samples=5000,digital_hash=str(i).zfill(64),raw_array_hash=('a'+str(i)).ljust(64,'0'),reason=''))
            c.write(out/'digital_hash_inventory.csv',hashes,HASH_FIELDS);(out/'input_receipt.json').write_text('{}')
            mock=types.SimpleNamespace(pnull=lambda rs:{'P_null':(sum(x['af_rule_AFAFL']-x['af_rule_AF'] for x in rs)/len(rs))**2})
            with patch.dict(sys.modules,{'t04_common':mock}):a=make_lock(out,rows,hashes,set(),set(),set())
            self.assertEqual(len(a),12);self.assertEqual(locked_rows(out),a)
            with self.assertRaisesRegex(RuntimeError,'DIGITAL_READ_AFTER_LOCK_FORBIDDEN'):digital_inventory(out,out,rows)
            with (out/'split_mimic.csv').open('a') as f:f.write('corrupt\n')
            with self.assertRaisesRegex(RuntimeError,'LOCK_HASH_MISMATCH'):locked_rows(out)
    def test_frozen_float32_and_canonical_hash_pc(self):
        if os.environ.get('T11A_REQUIRE_FROZEN')!='1':self.skipTest('Frozen PC-only dependency test')
        m,mode=get_pipeline();from t07b_common import canonical_digital_hash
        x=np.arange(60000,dtype=np.int32).reshape(5000,12)%30000
        self.assertEqual(m.float32_first(x).dtype,np.float32);self.assertEqual(canonical_digital_hash(x.astype(np.int16)),canonical_digital_hash(x.astype(np.int64)))

if __name__=='__main__':unittest.main(verbosity=2)
