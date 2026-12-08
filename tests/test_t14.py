"""Synthetic checks; no project data accessed by tests."""
import csv,math,sys,tempfile,unittest
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import t14_run as t
from t09_pool import dl,summary_bytes

def save(root,rel,rows):
    p=root/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(t.csv_blob(rows));return p

def fixture(root):
    d={};records=[];v=[];h=[];f=[]
    for i,c in enumerate(t.CO):
        for j,m in enumerate(t.ALLMODELS):
            e=.001*(i+1)+.0001*j;var=.0000002*(i+1);lo=e-.001;hi=e+.001
            r=dict(cohort=c,model=m,E=e,CI_low_95=lo,CI_high_95=hi,variance=var if m not in ('M1','M2') or c=='MIMIC' else 'NA',status='FROZEN',source='synthetic');records.append(r);d[c,m]=r
            if c=='MIMIC':h.append(dict(model=m,E_test=e,V_test=var,E_test_CI_low_95=lo,E_test_CI_high_95=hi))
            elif m in t.MODELS[1:]:v.append(dict(cohort=c,model=m,E=e,variance=var,ci_low_95=lo,ci_high_95=hi))
            elif m=='M3':
                f.append(dict(cohort=c,E=e,variance=var));save(root,t.ENDPOINT[c],[dict(model=m,metric='M3.E',point_estimate=e,ci_low_95=lo,ci_high_95=hi)])
        save(root,t.IO[c],[dict(model=m,variant='intercept_only',quantity='E',metric=m+'.IO.E',point_estimate=.001,ci_low_95=-.001,ci_high_95=.003) for m in ('M1','M2','M3')])
    save(root,t.SUMMARY,records);save(root,t.H3,h);save(root,t.FOREST,f);save(root,t.VAR,v)
    x=t.fit(dl,d,'M3',t.THREE);p=root/t.H2;p.write_bytes(summary_bytes('LSAS_SPH_GEORGIA',[],x))
    rows=[]
    for m in t.MODELS[1:]:
        x=t.fit(dl,d,m,t.THREE);rows.append(dict(model=m,cohorts='LSAS;SPH;GEORGIA',status='SECONDARY',**{k:v for k,v in x.items() if k not in ('weights_fixed','weights_random','h2_ci_excludes_zero')},**{'weight_'+c:w for c,w in zip(t.THREE,x['weights_random'])}))
    save(root,t.SECOND,rows)
    pins={}
    for folder in t.PINS:
        p=root/'outputs'/folder;m=p/'MANIFEST.sha256';m.write_text(''.join(f'{t.sha(q)}  {q.relative_to(p).as_posix()}\n' for q in sorted(p.rglob('*')) if q.is_file()),encoding='utf-8');pins[folder]=t.sha(m)
    return pins

class TestT14(unittest.TestCase):
    def test_dl_hand(self):
        x=dl([.1,.2,.4],[.01,.02,.03]);self.assertAlmostEqual(x['fixed_effect_E'],2/11,13);self.assertAlmostEqual(x['Q'],25/11,13);self.assertAlmostEqual(x['tau2'],.0025,13);self.assertAlmostEqual(x['I2_percent'],12,12);self.assertAlmostEqual(x['pooled_E'],.1881057268722467,13);self.assertEqual(x['prediction_df'],1)
    def test_zero_tau(self):
        x=dl([.1,.1,.1],[.02,.03,.04]);self.assertEqual(x['tau2'],0);self.assertEqual(x['I2_percent'],0)
    def test_invalid(self):
        for y,v in [([1],[.1]),([1,2],[.1,0]),([1,2],[float('nan'),.1])]:
            with self.assertRaises(RuntimeError):dl(y,v)
    def test_full_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=Path(tmp);pins=fixture(r);snap=t.verify(r,pins);first,p,rep=t.analyze(r,dl);second,_,_=t.analyze(r,dl);self.assertEqual(first,second);t.check(r,snap);self.assertEqual(len(p),14);self.assertEqual(len(rep),66);self.assertTrue(all(x['result']=='PASS' for x in rep));self.assertEqual(sum(x['k']==2 for x in p),2)
            for x in p:
                if x['model'] in ('M4','M5'):self.assertNotIn('MIMIC',x['cohorts'])
                if x['k']==2:
                    for k in ('tau2','I2_percent','Q','prediction_low_95','prediction_high_95','prediction_df'):self.assertEqual(x[k],'NA')
                    d=t.summary(r);z=t.fit(dl,d,x['model'],('SPH','GEORGIA'));self.assertEqual(x['pooled_E'],z['pooled_E'])
            ct=list(csv.DictReader(first['cohort_table_full_vs_intercept_only.csv'].decode().splitlines()));self.assertEqual(len(ct),22);self.assertEqual(sum(x['E_intercept_only']=='NA' for x in ct),10);self.assertTrue(all(x['status']=='EXPLORATORY' for x in ct));self.assertEqual(len(list(csv.DictReader(first['heterogeneity_with_without_lsas.csv'].decode().splitlines()))),8)
    def test_repro_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=Path(tmp);fixture(r);p=r/t.H2
            with p.open(newline='') as f:rows=list(csv.DictReader(f))
            rows[0]['pooled_E']=str(float(rows[0]['pooled_E'])+1e-7);save(r,t.H2,rows);b,p,rep=t.analyze(r,dl);self.assertIsNone(p);self.assertEqual(set(b),{'reproduction_check.csv'});self.assertTrue(any(x['result']=='FAIL' for x in rep))
    def test_manifest_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=Path(tmp);pins=fixture(r);t.verify(r,pins);p=r/t.SUMMARY;p.write_bytes(p.read_bytes()+b'\n')
            with self.assertRaisesRegex(RuntimeError,'MANIFEST_MEMBER'):t.verify(r,pins)
    def test_parse_guard(self):
        with self.assertRaisesRegex(RuntimeError,'NON_AGGREGATE_PARSE_DENIED'):t.read(Path('.'),'outputs/T05/scores_lsas_test.csv','x')
    def test_decision(self):
        self.assertIn('present outside',t.decision(dict(ci_low_95=.001,ci_high_95=.002)));self.assertIn('depends on LSAS',t.decision(dict(ci_low_95=0,ci_high_95=.002)));self.assertIn('entirely negative',t.decision(dict(ci_low_95=-.002,ci_high_95=-.001)))
    def test_unknown_or_missing_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=Path(tmp);fixture(r);save(r,t.SUMMARY,[dict(cohort='LSAS',model='M3')])
            with self.assertRaisesRegex(RuntimeError,'SCHEMA'):t.summary(r)

if __name__=='__main__':unittest.main(verbosity=2)
