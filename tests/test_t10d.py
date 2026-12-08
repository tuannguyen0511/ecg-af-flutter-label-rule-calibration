import csv,hashlib,io,os,shutil,sys,tempfile,unittest,zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import t10d_main as m
from t10d_form import form,paper

class TestT10D(unittest.TestCase):
    def cases(self):
        return m.numbered([[(i,f'A{i:05d}') for i in range(1,151,2)],[(i,f'A{i:05d}') for i in range(1,201) if i not in range(1,151,2)]])
    def test_numbering(self):
        a,b=self.cases();self.assertEqual((len(a),len(b)),(75,125));self.assertEqual((a[0]['number'],a[-1]['number'],b[0]['number'],b[-1]['number']),('001','075','076','200'));self.assertEqual(a[1]['original_reading_order'],3)
    def test_duplicate_and_order(self):
        a=[(i,f'A{i:05d}') for i in range(1,76)];b=[(i,f'A{i:05d}') for i in range(76,201)]
        with self.assertRaises(m.GateError):m.numbered([a,[(76,a[0][1])]+b[1:]])
        with self.assertRaises(m.GateError):m.numbered([a[::-1],b])
    def test_manifest(self):
        h='a'*64;self.assertEqual(m.parse_manifest(h+'  reader_package/A.png\n'),{'reader_package/A.png':h})
        for n in ('../x','/x','C:/x','a\\b','a/../b'):
            with self.assertRaises(m.GateError):m.parse_manifest(h+'  '+n)
        with self.assertRaises(m.GateError):m.parse_manifest(h+'  x\n'+h+'  X')
    def test_scan(self):
        for t in ('batch','AF_only','PTB-XL','SNOMED','JS000123','426783006','priority','group','key','subset'):
            with self.assertRaises(m.GateError):m.scan(t,'mock')
        m.scan('OTHER rhythm (neither) AF+AFL Set1','mock')
    def test_form_paper(self):
        for i,rows in enumerate(self.cases(),1):
            cs=m.public_cases(rows);f=form(f'Set{i}',cs);m.scan(f,'form');m.form_validate(f,cs);m.scan(paper(f'Set{i}',cs),'paper');self.assertEqual(paper(f'Set{i}',cs).count('<section class="page">'),3 if i==1 else 5)
    def test_sheet_validation(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'s.csv';p.write_text('reading_order,code,reading,confidence,comment\n2,ABCDEF,,,\n1,123456,,,\n');self.assertEqual(m.sheet(p,2),[(1,'123456'),(2,'ABCDEF')]);p.write_text('reading_order,code,reading,confidence,comment\n1,ABCDEF,AF,1,\n');
            with self.assertRaises(m.GateError):m.sheet(p,1)
    def test_end_to_end_fixture(self):
        # Synthetic byte blobs only. All production reads are pinned; deliberately do not create a private file.
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/'NCHU_5090_A03';base=root/'outputs/T10C_R1';rp=base/'reader_package';(rp/'print').mkdir(parents=True);(root/'reports').mkdir();inst=root/'documents/reader_instructions/ECG_reader_instructions_VI_EN.html';inst.parent.mkdir(parents=True);inst.write_bytes(b'<!doctype html><html><body>Read ECG.</body></html>')
            for i,rows in enumerate(self.cases(),1):
                with (rp/f'reader_sheet_part{i}.csv').open('w',newline='') as f:
                    w=csv.writer(f);w.writerow(m.SHEET_COLS);w.writerows((z['original_reading_order'],z['code'],'','','') for z in rows[::-1])
                for z in rows:
                    c=z['code'];(rp/(c+'.png')).write_bytes(b'PNG fixture '+c.encode());(rp/'print'/(c+'.pdf')).write_bytes(b'PDF fixture '+c.encode())
            mp=base/'MANIFEST.sha256';mp.write_text(''.join(f'{m.digest(p)}  {p.relative_to(base).as_posix()}\n' for p in sorted(rp.rglob('*')) if p.is_file())+'0'*64+'  private/DO_NOT_OPEN.csv\n')
            doctor=root/'Doctor';rep=root/'reports/NCHU_5090_A03-T10D_REPORT.md'
            with patch.object(m,'PIN_MANIFEST',m.digest(mp)),patch.object(m,'PIN_INSTRUCTIONS',m.digest(inst)),patch.object(m.shutil,'which',return_value=None):
                with redirect_stdout(io.StringIO()):m.build(root,doctor,rep)
            self.assertTrue(rep.read_text(encoding='utf-8').rstrip().endswith('T10D_PASS SET1=75 SET2=125 FORM_LOGIC=NOT_RUN'));self.assertEqual(len(m.parse_manifest((doctor/'MANIFEST.sha256').read_text())),409)
            for i,n in [(1,153),(2,253)]:
                with zipfile.ZipFile(doctor/f'ECG_Set{i}.zip') as z:self.assertEqual(len(z.namelist()),n);self.assertTrue(all(x.startswith(f'ECG_Set{i}/') for x in z.namelist()));self.assertIsNone(z.testzip())
            self.assertFalse((base/'private').exists())
    def test_input_tamper(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'x';p.write_bytes(b'original');h=m.digest(p);p.write_bytes(b'changed');
            with self.assertRaises(m.GateError):m.verify(p,h)
    def test_missing_reference(self):
        cs=m.public_cases(self.cases()[0]);f=form('Set1',cs).replace("'images/'+c.number+'_'+c.code+'.png'","'elsewhere/'+c.number+'_'+c.code+'.png'")
        with self.assertRaises(m.GateError):m.form_validate(f,cs)

if __name__=='__main__':unittest.main(verbosity=2)
