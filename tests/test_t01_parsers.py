"""Pure unit tests for G0 T01 (no dataset, network, or models required)."""
import io
import os
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
try:
    import wfdb
except ImportError:
    sys.modules['wfdb']=types.ModuleType('wfdb')  # Parser tests require no waveform lib.

import numpy as np
from t01_common import parse_scp_dict, parse_dx, category, CATS, csv_bytes, sha256_bytes
from t01_integrity import safe_zip_path, read_official_manifest, archive_entries, resolve_manifest
from t01_label_audit import read_comments, scp_statements, signal_digest, clip_rails, \
    counts_table, patient_rows, brier_table, ptb_likelihood_count


class TestT01Parsers(unittest.TestCase):
    def test_scp_likelihood_dict(self):
        self.assertEqual(parse_scp_dict("{'AFIB': 100.0, 'AFLT': 50, 'NORM': 0}"),
                         {'AFIB':100.,'AFLT':50.,'NORM':0.})
        for s in ('',"{'AFIB': -1}","{'AFIB': float('nan')}","['AFIB']",'not a dictionary'):
            with self.assertRaises((ValueError,SyntaxError,TypeError,NameError)):
                parse_scp_dict(s)

    def test_dx_multicode_empty(self):
        self.assertEqual(parse_dx('164889003, 164890007;426783006'),
                         ['164889003','164890007','426783006'])
        self.assertEqual(parse_dx(''),[])
        self.assertEqual(parse_dx(None),[])
        self.assertEqual(parse_dx('Unknown, nan'),[])
        self.assertEqual(parse_dx('a,b,a'),['a','b'])

    def test_category_five_cases(self):
        self.assertEqual([category(a,b,ok) for a,b,ok in
                          [(True,False,True),(False,True,True),(True,True,True),
                           (False,False,True),(True,True,False)]],list(CATS))

    def test_header_dx(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'x.hea'
            path.write_text('x 12 500 5000\n#Age: 32\n#Sex: F\n#Dx: 164889003,164890007\n#Hx: Unknown\n')
            v,_=read_comments(path)
            self.assertEqual(parse_dx(','.join(v['dx'])),['164889003','164890007'])
            path.write_text('x 12 500 5000\n#Dx:\n')
            v,_=read_comments(path)
            self.assertEqual(parse_dx(','.join(v['dx'])),[])

    def test_scp_category_dictionary_data_driven(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'scp_statements.csv'
            path.write_text('scp_code,description,rhythm,diagnostic\n'
                            'XAF,Atrial fibrillation,1,0\n'
                            'XAFL,Atrial flutter,1,0\n'
                            'NS,Normal sinus rhythm,1,0\n')
            m,af,afl,rows=scp_statements(path)
            self.assertEqual(af,{'XAF'});self.assertEqual(afl,{'XAFL'})
            self.assertEqual(len(rows),3)

    def test_zip_path_traversal_and_symlink(self):
        for bad in ('../a','/etc/passwd','a/../../x','C:/a','a\\b','CON/x','a/b. '):
            with self.assertRaises(RuntimeError):safe_zip_path(bad)
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'a.zip'
            with zipfile.ZipFile(path,'w') as z:
                z.writestr('package/x.dat','abc')
            with zipfile.ZipFile(path) as z:
                self.assertEqual(len(archive_entries(z)),1)
            resolution,missing,ambiguous,extras=resolve_manifest(
                {'x.dat':'deadbeef'},[Path('package/x.dat')])
            self.assertEqual(resolution['x.dat'].as_posix(),'package/x.dat')
            self.assertEqual(missing,[]);self.assertEqual(ambiguous,[]);self.assertEqual(extras,[])

    def test_official_checksums(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'SHA256SUMS'
            p.write_text('a'*64+'  ./some/record.dat\n'+'b'*64+' *other.csv\n')
            d=read_official_manifest(p)
            self.assertEqual(d['some/record.dat'],'a'*64)
            self.assertEqual(d['other.csv'],'b'*64)

    def test_digest_digital_values_and_shape(self):
        a=np.asarray([[1,-2],[3000,5]],dtype=np.int16)
        b=a.astype(np.int64)
        self.assertEqual(signal_digest(a),signal_digest(b))
        self.assertNotEqual(signal_digest(a),signal_digest(a.T))
        self.assertEqual(clip_rails('16'),(-32768,32767))
        self.assertEqual(clip_rails('212'),(-2048,2047))

    def test_patient_aggregation_and_counts(self):
        records=[]
        for rid,pid,cat,af,afl,age,fold in [
            ('1','1','AF_only',1,0,'32','1'),('2','1','AFL_only',0,1,'34','2'),
            ('3','2','unreadable',0,0,'','1'),('4','3','neither',0,0,'17','1')]:
            records.append(dict(record_id=rid,patient_key=pid,category=cat,
                                af_code_present=af,afl_code_present=afl,age=age,
                                age_status=('missing_age' if not age else ('age_ge_18' if int(age)>=18 else 'age_below_18')),
                                strat_fold=fold))
        p,cross,hist=patient_rows(records,'ptbxl')
        self.assertEqual(len(p),3);self.assertEqual(len(cross),1)
        self.assertEqual(next(x for x in p if x['patient_key']=='1')['category'],'AF_and_AFL')
        counts=counts_table('ptbxl',records,p)
        all_records=next(x for x in counts if x['analysis_unit']=='record' and x['strat_fold']=='ALL'
                         and x['subset']=='all')
        self.assertEqual(all_records['N'],4)
        self.assertEqual(sum(all_records[k] for k in CATS),4)

    def test_brier_exact(self):
        r=[dict(category=c) for c in ['AFL_only','neither','AF_only','AFL_only']]
        values=brier_table(r,[])
        self.assertEqual(values[0]['delta_brier'],'0.450000000000')
        self.assertEqual(values[-1]['delta_brier'],'0.000000000000')

    def test_ptb_likelihood_modes(self):
        records=[dict(record_id='1',patient_key='p1',age='34',age_status='age_ge_18',
                      strat_fold='1',category='AF_only',af_codes='AFIB',afl_codes='',
                      af_code_present=1,afl_code_present=0),
                 dict(record_id='2',patient_key='p2',age='45',age_status='age_ge_18',
                      strat_fold='1',category='AFL_only',af_codes='',afl_codes='AFLT',
                      af_code_present=0,afl_code_present=1)]
        counts=ptb_likelihood_count(records,{'1':{'AFIB':100.},'2':{'AFLT':50.}})
        c=next(x for x in counts if x['likelihood_mode']=='exact_100'
               and x['analysis_unit']=='record' and x['strat_fold']=='ALL' and x['subset']=='all')
        self.assertEqual((c['AF_only'],c['AFL_only'],c['neither']),(1,0,1))

    def test_csv_determinism(self):
        a=csv_bytes(['id','x'],[dict(id='1',x='a'),dict(id='2',x='b')])
        self.assertEqual(a,csv_bytes(['id','x'],[dict(id='1',x='a'),dict(id='2',x='b')]))
        self.assertEqual(sha256_bytes(a),sha256_bytes(a))

if __name__=='__main__':unittest.main()
