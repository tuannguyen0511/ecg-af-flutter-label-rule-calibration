import sys,unittest,tempfile,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from t06_common import csv_bytes
from t06_tables import make_tables,plot_audit

class SyntheticPresentation(unittest.TestCase):
    def test_all_tables_figures_byte_identical_and_no_test_score(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for k in ('T03','T04','T05'):(root/'outputs'/k).mkdir(parents=True)
            def write(k,n,rows):
                assert rows
                path=root/'outputs'/k/n
                path.write_bytes(csv_bytes(list(rows[0]),rows))
            write('T03','lsas_cohort_flow.csv',[
              dict(analysis_set='primary',step='0',rule='all',n_removed='0',n_remaining='45152',AF='1780',AFL='8060',AF_only='1780',AFL_only='8060')])
            write('T04','a4_cohort_flow.csv',[
              dict(step='1',rule='primary',N='9790',AF_only='1764',AFL_only='444',neither='7582',n_AF='1764',n_AFAFL='2208')])
            write('T03','ptbxl_fold_counts.csv',[
              dict(strat_fold=str(i),N='100',AFIB_only='10',AFLT_only='2',both='0',neither='88',n_patients='90') for i in range(1,11)])
            write('T04','ptb_fold_metrics.csv',[
              dict(model=m,fold=str(f),metric=metric,value='0.923498',ci_low='0.814341',ci_high='0.972131',bootstrap_resamples='2000',bootstrap_invalid='0')
              for m in ('M1','M2','M3') for f in (9,10) for metric in ('AUROC','AUPRC','Brier')])
            write('T05','cell_metrics.csv',[
              dict(model=m,cell=c,calibration_rule='AF' if c in ('C1','C2') else 'ALL',
              test_rule='AF' if c in ('C1','C4') else 'ALL',quantity=q,threshold_logit='0.5',
              metric=f'{m}.{c}.{q}',point_estimate='20' if q.startswith('AFL_only_') else '0.139345',
              ci_low_95='12' if q.startswith('AFL_only_') else '0.119156',
              ci_high_95='30' if q.startswith('AFL_only_') else '0.153312',bootstrap_valid='2000',bootstrap_invalid='0')
              for m in ('M1','M2','M3') for c in ('C1','C2','C3','C4') for q in (
                 'brier','test_cal_intercept','test_cal_slope','AUPRC','sensitivity','specificity','AFL_only_positive','AFL_only_negative')])
            r1=lambda model:dict(model=model,metric=model+'.E',point_estimate='0.093453',ci_low_95='0.05072',ci_high_95='0.10641',bootstrap_valid='2000',bootstrap_invalid='0',confirmatory_criterion='NOT_APPLICABLE')
            write('T05','primary_endpoint.csv',[r1('M3')])
            write('T05','secondary_models_endpoint.csv',[dict(r1(m),quantity='E') for m in ('M1','M2')])
            write('T05','intercept_only_variant.csv',[dict(r1('M3'),variant='intercept_only',cell='C1',quantity='Brier')])
            write('T05','source_only.csv',[dict(r1('M3'),variant='source_only',test_rule='AF',quantity='Brier')])
            budget=[dict(budget_n=str(b),metric=k,mean='0.01345',percentile_2p5='0.0113',percentile_97p5='0.02345',
              repeats_requested='200',repeats_valid='200',repeats_skipped='0',skipped_absent_class='0',skipped_fit_failure='0') for b in (50,100,200,500) for k in ('P_model','E')]
            write('T05','label_budget.csv',budget)
            write('T05','between_model_brier.csv',[dict(r1('M3'),model_a='M3',model_b='M1',cell='C1',quantity='Brier_difference')])
            write('T05','sex_subgroups_exploratory.csv',[dict(r1('M3'),sex='Female',N_test='1000',comparison='M3',quantity='E',cell='')])
            write('T05','v1_consistency.csv',[dict(model='M3',N_test='4895',N_AFL_only='222',delta_formula='0.012345',delta_observed='0.012345',absolute_difference='0')])
            for i in range(1,5):
                write('T05',f'calibration_plot_m3_C{i}.csv',[
                   dict(model='M3',cell=f'C{i}',calibration_rule='AF',test_rule='AF',bin=str(j),n='10',
                     mean_pred=str((j-.5)/10),observed_rate=str(j/10)) for j in range(1,11)])
            # Deliberately NO scores_lsas_test.csv: code must not need it.
            blobs1=make_tables(root)
            blobs2=make_tables(root)
            self.assertEqual(set(blobs1),set(blobs2))
            self.assertEqual({k:hashlib.sha256(v).hexdigest() for k,v in blobs1.items()},
                             {k:hashlib.sha256(v).hexdigest() for k,v in blobs2.items()})
            self.assertTrue(blobs1['figure_t05_m3_calibration_2x2.png'].startswith(b'\x89PNG'))
            self.assertIn(b'0.1393',blobs1['table3_four_cell_metrics.csv'])
            self.assertIn(b'0.923',blobs1['table2_ptb_fold_performance.csv'])
            self.assertIn('table1_cohort_flow.tex',blobs1)
            groups={g:[{'M3_AF':1.0,'M3_AFLT':0.1}] for g in ('G1','G2','G3','G4','G5')}
            batches=[dict(batch_1='01',median_M3_AF_logit_164890007='1')]
            p1={};plot_audit(groups,batches,p1)
            p2={};plot_audit(groups,batches,p2)
            self.assertEqual(p1,p2)


from t06_common import verify_project_state

class ProjectStateRegression(unittest.TestCase):
    def validate(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'PROJECT_STATE.md'
            p.write_text(text,encoding='utf-8')
            verify_project_state(p)

    def test_colon_id_space_valid(self):
        self.validate('PROJECT_ID: NCHU_5090_A03\n')

    def test_equals_id_valid(self):
        self.validate('PROJECT_ID=NCHU_5090_A03\n')

    def test_surrounding_whitespace_and_tabs_valid(self):
        self.validate('  PROJECT_ID \t:  \tNCHU_5090_A03   \n')

    def test_markdown_without_project_id(self):
        self.validate('# PROJECT STATE\nProject: NCHU_5090_A03\n')

    def test_mismatch_still_blocked(self):
        with self.assertRaisesRegex(RuntimeError,'T06_PROJECT_STATE_MISMATCH'):
            self.validate('PROJECT_ID: ANOTHER_PROJECT\n')

    def test_empty_value_still_blocked(self):
        with self.assertRaisesRegex(RuntimeError,'T06_PROJECT_STATE_MISMATCH'):
            self.validate('PROJECT_ID:  \n')

    def test_duplicate_conflicting_id_still_blocked(self):
        with self.assertRaisesRegex(RuntimeError,'T06_PROJECT_STATE_MISMATCH'):
            self.validate('PROJECT_ID=NCHU_5090_A03\nPROJECT_ID=WRONG\n')

    def test_newline_cannot_hide_mismatch(self):
        with self.assertRaisesRegex(RuntimeError,'T06_PROJECT_STATE_MISMATCH'):
            self.validate('PROJECT_ID: \nPROJECT_ID: NCHU_5090_A03\n')

    def test_missing_file_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            verify_project_state(Path(tmp)/'PROJECT_STATE.md')


if __name__=='__main__':unittest.main()
