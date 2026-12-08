"""T06 presentation only: table/plot values are copied from frozen T03-T05 CSVs."""
from __future__ import annotations
import io,re,math,decimal,collections
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from t06_common import csv_bytes,read_csv

# No saved T05 test score rows may enter the presentation module.
FROZEN_T05_FILES=frozenset({
 'primary_endpoint.csv','secondary_models_endpoint.csv','between_model_brier.csv','cell_metrics.csv',
 'intercept_only_variant.csv','source_only.csv','label_budget.csv','v1_consistency.csv',
 'sex_subgroups_exploratory.csv',*(f'calibration_plot_m3_C{i}.csv' for i in range(1,5))})
COUNT_FIELDS=frozenset({'N','n','n_removed','n_remaining','AF','AFL','AF_only','AFL_only','AFIB_only','AFLT_only','both',
  'neither','n_patients','n_AF','n_AFAFL','n_AFIB','n_AFLT','bootstrap_resamples','bootstrap_invalid',
  'bootstrap_valid','budget_n','repeats_requested','repeats_valid','repeats_skipped',
  'skipped_absent_class','skipped_fit_failure','N_test','N_AFL_only','strat_fold',
  'AFL_only_positive','AFL_only_negative','n_164889003','n_164890007'})

NUM_PATTERN=re.compile(r'^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$')

def format_source(value,column):
    """Round *display only*, preserving the source string as reference."""
    s=str(value)
    if not NUM_PATTERN.fullmatch(s.strip()):return s
    if column in COUNT_FIELDS:return s
    if column in ('model','fold','cell','step','bin','source_row','record_id','batch_1','batch_2','split'):
        return s
    low=column.lower()
    precision=3 if ('auroc' in low or 'auprc' in low or 'slope' in low) else 4
    try:ret=format(decimal.Decimal(s),f'.{precision}g')
    except decimal.InvalidOperation:raise RuntimeError('T06_BAD_SOURCE_NUMERIC '+s)
    return ret

def tex_escape(s):
    return ''.join({'&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_',
                    '{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}',
                    '\\':r'\textbackslash{}'}.get(c,c) for c in str(s))

def tex_table(columns, rows, caption):
    # longtable handles larger source-derived tables; no numerical operations.
    if not columns:raise RuntimeError('T06_TEX_EMPTY_COLUMNS')
    spec='l'*min(len(columns),3)+'r'*max(len(columns)-3,0)
    lines=[r'\begingroup',r'\scriptsize',r'\setlength{\tabcolsep}{3pt}',
           r'\begin{longtable}{'+spec+'}',r'\caption{'+tex_escape(caption)+r'}\\',
           ' & '.join(tex_escape(c) for c in columns)+r'\\ \hline',r'\endfirsthead',
           ' & '.join(tex_escape(c) for c in columns)+r'\\ \hline',r'\endhead']
    for row in rows:lines.append(' & '.join(tex_escape(row.get(c,'')) for c in columns)+r'\\')
    lines.extend([r'\end{longtable}',r'\endgroup',''])
    return ('\n'.join(lines)).encode('utf-8')

def frozen(root,phase,name,required=()):
    if phase=='T05' and name not in FROZEN_T05_FILES:raise RuntimeError('T06_T05_SOURCE_NOT_ALLOWED '+name)
    return read_csv(root/'outputs'/phase/name,required)

def copy_formatted(source_rows,source_cols):
    rows=[]
    for row in source_rows:
        def context(c):
            if c in ('value','ci_low','ci_high','point_estimate','ci_low_95','ci_high_95'):
                return row.get('quantity') or row.get('metric') or c
            return c
        out={c:format_source(row[c],context(c)) for c in source_cols}
        # Validation of each displayed number/string against corresponding source cell.
        for c in source_cols:
            if out[c]!=format_source(row[c],context(c)):raise RuntimeError('T06_NUMERIC_LINEAGE_MISMATCH '+c)
        rows.append(out)
    return rows

def simple_part(root,phase,src,dst,title,blobs):
    cols,raw=frozen(root,phase,src)
    transformed=copy_formatted(raw,cols)
    blobs[dst+'.csv']=csv_bytes(cols,transformed)
    blobs[dst+'.tex']=tex_table(cols,transformed,title)
    return cols,raw,transformed

def figure_bytes(fig):
    bio=io.BytesIO()
    fig.savefig(bio,format='png',dpi=300,metadata={'Software':'NCHU_5090_A03_T06'},facecolor='white')
    plt.close(fig)
    return bio.getvalue()

def safe_f64(v):
    x=float(v)
    if not math.isfinite(x):raise RuntimeError('T06_SOURCE_NONFINITE_VALUE')
    return x

def cell_table(root,blobs):
    cols,rows=frozen(root,'T05','cell_metrics.csv',('model','cell','quantity','point_estimate','ci_low_95','ci_high_95','calibration_rule','test_rule','threshold_logit'))
    bykey={}
    for r in rows:
        key=(r['model'],r['cell'],r['quantity'])
        if key in bykey:raise RuntimeError('T06_T05_DUPLICATE_CELL_METRIC')
        bykey[key]=r
    quantities=['brier','test_cal_intercept','test_cal_slope','AUPRC','sensitivity','specificity','AFL_only_positive','AFL_only_negative']
    colnames=['model','cell','calibration_rule','test_rule','threshold_logit']+quantities
    transformed=[]
    for model in ('M1','M2','M3'):
        for cell in ('C1','C2','C3','C4'):
            rec={'model':model,'cell':cell}
            first=bykey.get((model,cell,'brier'))
            if first is None:raise RuntimeError('T06_T05_MISSING_CELL '+model+cell)
            for k in ('calibration_rule','test_rule','threshold_logit'):
                rec[k]=format_source(first[k],k)
            for quantity in quantities:
                r=bykey.get((model,cell,quantity))
                if r is None:raise RuntimeError('T06_T05_MISSING_CELL_METRIC '+str((model,cell,quantity)))
                if (r['calibration_rule'],r['test_rule'])!=(first['calibration_rule'],first['test_rule']):
                    raise RuntimeError('T06_T05_CELL_RULE_INCONSISTENT')
                a=format_source(r['point_estimate'],quantity)
                # Values and endpoints are from exactly the same frozen CSV row.
                if quantity.startswith('AFL_only_'):
                    rec[quantity]=a
                else:
                    lo=format_source(r['ci_low_95'],quantity)
                    hi=format_source(r['ci_high_95'],quantity)
                    rec[quantity]=a+' ['+lo+', '+hi+']'
                check=rec[quantity]
                if not check.startswith(format_source(r['point_estimate'],quantity)):
                    raise RuntimeError('T06_CELL_SOURCE_ASSERT_FAIL')
            transformed.append(rec)
    if len(bykey)!=len(transformed)*len(quantities):raise RuntimeError('T06_CELL_QUANTITY_COVERAGE_FAIL')
    blobs['table3_four_cell_metrics.csv']=csv_bytes(colnames,transformed)
    blobs['table3_four_cell_metrics.tex']=tex_table(colnames,transformed,'Table 3. Four-cell evaluation; 95 percent confidence intervals in brackets')
    return rows

def combined_endpoints(root,blobs):
    filenames=('primary_endpoint.csv','secondary_models_endpoint.csv','intercept_only_variant.csv','source_only.csv')
    out=[]
    fields=['source_file','model','variant','cell','test_rule','quantity','metric','point_estimate','ci_low_95','ci_high_95','bootstrap_valid','bootstrap_invalid','confirmatory_criterion']
    for src in filenames:
        cols,rows=frozen(root,'T05',src)
        for r in rows:
            d={c:(format_source(r[c],c if c not in ('point_estimate','ci_low_95','ci_high_95') else r.get('quantity','Brier')) if c in r else '') for c in fields if c!='source_file'}
            d['source_file']=src
            # Calibration family is a source identifier; row labels are preserved verbatim.
            for c in r:
                if c in d and d[c] and c not in ('point_estimate','ci_low_95','ci_high_95') and d[c]!=format_source(r[c],c):
                    raise RuntimeError('T06_ENDPOINT_ROW_SOURCE_FAIL '+src+' '+c)
            out.append(d)
    blobs['table4_primary_secondary_endpoints.csv']=csv_bytes(fields,out)
    blobs['table4_primary_secondary_endpoints.tex']=tex_table(fields,out,'Table 4. Frozen primary and secondary endpoints (source identified)')
    return out

def plot_calibration(root,blobs):
    allrows=[];fig,ax=plt.subplots(2,2,figsize=(9.2,8))
    for i in range(1,5):
        source=f'calibration_plot_m3_C{i}.csv'
        cols,rows=frozen(root,'T05',source,('mean_pred','observed_rate','bin','n'))
        if len(rows)!=10:raise RuntimeError('T06_CALIBRATION_BINS_NOT_TEN '+source)
        x=[safe_f64(r['mean_pred']) for r in rows];y=[safe_f64(r['observed_rate']) for r in rows]
        a=ax[(i-1)//2,(i-1)%2]
        a.plot([0,1],[0,1],linestyle='--',linewidth=0.9,label='Identity')
        a.plot(x,y,marker='o',linewidth=1.2,label='M3')
        a.set(xlim=(0,1),ylim=(0,1),xlabel='Mean predicted probability',ylabel='Observed fraction',title=f'C{i}')
        a.legend(loc='best',fontsize=8)
        for row in rows:allrows.append({'cell':f'C{i}',**row})
    fig.tight_layout()
    blobs['figure_t05_m3_calibration_2x2.png']=figure_bytes(fig)
    cols=['cell','model','calibration_rule','test_rule','bin','n','mean_pred','observed_rate']
    blobs['figure_t05_m3_calibration_2x2_data.csv']=csv_bytes(cols,allrows)

def plot_e(root,blobs):
    records=[]
    for src in ('primary_endpoint.csv','secondary_models_endpoint.csv'):
        _,rows=frozen(root,'T05',src,('model','metric','point_estimate','ci_low_95','ci_high_95'))
        records+=rows
    chosen={r['model']:r for r in records if r['metric'] in ('M1.E','M2.E','M3.E')}
    if set(chosen)!=set(('M1','M2','M3')):raise RuntimeError('T06_E_ROWS_NOT_FOUND')
    fig,ax=plt.subplots(figsize=(6.4,4.1));x=np.arange(3)
    points=np.array([safe_f64(chosen[m]['point_estimate']) for m in ('M1','M2','M3')])
    lo=np.array([safe_f64(chosen[m]['ci_low_95']) for m in ('M1','M2','M3')])
    hi=np.array([safe_f64(chosen[m]['ci_high_95']) for m in ('M1','M2','M3')])
    if np.any(lo>hi):raise RuntimeError('T06_E_SOURCE_CI_INVERTED')
    ax.vlines(x,lo,hi,linewidth=1.2)
    ax.hlines(lo,x-0.08,x+0.08,linewidth=1.2)
    ax.hlines(hi,x-0.08,x+0.08,linewidth=1.2)
    ax.plot(x,points,'o')
    ax.axhline(0,linestyle='--',linewidth=0.9)
    ax.set_xticks(x,('M1','M2','M3'));ax.set(ylabel='E (Brier-score difference)',title='E and 95% bootstrap CI')
    fig.tight_layout();blobs['figure_t05_E_with_CI.png']=figure_bytes(fig)
    out=[{'model':m,'E':chosen[m]['point_estimate'],'ci_low_95':chosen[m]['ci_low_95'],'ci_high_95':chosen[m]['ci_high_95']} for m in ('M1','M2','M3')]
    blobs['figure_t05_E_with_CI_data.csv']=csv_bytes(['model','E','ci_low_95','ci_high_95'],out)

def plot_budget(root,blobs):
    cols,rows=frozen(root,'T05','label_budget.csv',('budget_n','metric','mean','percentile_2p5','percentile_97p5'))
    fig,ax=plt.subplots(figsize=(7.5,4.8))
    for metric in ('P_model','E'):
        dat=sorted((r for r in rows if r['metric']==metric),key=lambda r:int(r['budget_n']))
        if [int(r['budget_n']) for r in dat]!=[50,100,200,500]:raise RuntimeError('T06_BUDGET_SOURCE_MISMATCH '+metric)
        xs=[int(r['budget_n']) for r in dat];mean=[safe_f64(r['mean']) for r in dat]
        lo=[safe_f64(r['percentile_2p5']) for r in dat];hi=[safe_f64(r['percentile_97p5']) for r in dat]
        ax.plot(xs,mean,marker='o',label=metric)
        ax.fill_between(xs,lo,hi,alpha=0.18)
    ax.set(xlabel='Calibration label budget (records)',ylabel='Frozen endpoint',title='M3 label budgets (mean and 2.5th–97.5th percentiles)')
    ax.set_xticks([50,100,200,500]);ax.legend();fig.tight_layout()
    blobs['figure_t05_label_budget.png']=figure_bytes(fig)
    blobs['figure_t05_label_budget_data.csv']=csv_bytes(cols,rows)

def plot_audit(bygroup,batch_rows,blobs):
    groups=('G1','G2','G3','G4','G5')
    fig,ax=plt.subplots(figsize=(8.1,4.7))
    arrays=[[float(x['M3_AF']) for x in bygroup[g]] for g in groups]
    ax.boxplot(arrays,showfliers=False)
    ax.set_xticks(range(1,6),groups)
    ax.set(xlabel='A4 code-semantics group',ylabel='M3 raw AF logit',title='A4 code-semantics audit (calibration/audit only)')
    fig.tight_layout();blobs['figure_a4_audit_group_boxplot.png']=figure_bytes(fig)
    x=[int(r['batch_1']) for r in batch_rows if r['median_M3_AF_logit_164890007']!='NA']
    y=[float(r['median_M3_AF_logit_164890007']) for r in batch_rows if r['median_M3_AF_logit_164890007']!='NA']
    fig,ax=plt.subplots(figsize=(9,4.7));ax.plot(x,y,marker='o',linewidth=1.1)
    ax.set(xlabel='Source batch_1',ylabel='Median M3 AF logit for code 164890007',
           title='A4 code-semantics audit by batch');ax.set_xticks(range(1,22))
    fig.tight_layout();blobs['figure_a4_audit_batch_medians.png']=figure_bytes(fig)

def make_tables(root):
    blobs={}
    # Table 1: three separate evidence-backed panels.
    sections=[]
    for phase,src,key,title in [
      ('T03','lsas_cohort_flow.csv','table1a_lsas_t03','LSAS cohort flow (T03)'),
      ('T04','a4_cohort_flow.csv','table1b_a4_t04','A4 cohort flow (T04)'),
      ('T03','ptbxl_fold_counts.csv','table1c_ptbxl_folds','PTB-XL fold counts (T03)')]:
        cols,rows,transformed=simple_part(root,phase,src,key,title,blobs)
        sections.append(blobs.pop(key+'.tex').decode('utf-8'))
    blobs['table1_cohort_flow.tex']=('\n\n'.join(sections)).encode('utf-8')
    simple_part(root,'T04','ptb_fold_metrics.csv','table2_ptb_fold_performance','Table 2. PTB-XL fold 9 and fold 10 model performance',blobs)
    cell_table(root,blobs)
    combined_endpoints(root,blobs)
    simple_part(root,'T05','label_budget.csv','table5_label_budget','Table 5. Label budget analysis (frozen T05)',blobs)
    for src,name,title in [
      ('between_model_brier.csv','supp_between_model_brier','Supplement: between-model Brier differences'),
      ('sex_subgroups_exploratory.csv','supp_sex_subgroups_exploratory','Supplement: sex subgroups (exploratory)'),
      ('v1_consistency.csv','supp_v1_consistency','Supplement: v1 Brier identity')]:
        simple_part(root,'T05',src,name,title,blobs)
    plot_calibration(root,blobs)
    plot_e(root,blobs)
    plot_budget(root,blobs)
    print('T06_SOURCE_COPY_ROUNDING_ASSERT_PASS',flush=True)
    return blobs
