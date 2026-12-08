"""A6 §7 DerSimonian–Laird pooling of frozen A5 M3 E; no waveform access."""
from __future__ import annotations
import argparse,io,json,math,sys,traceback
from pathlib import Path
import numpy as np
from scipy.stats import norm,t as student_t
from t09_common import (root_path,receipt,read_csv,require,csv_bytes,stable_write,
                        checksum_inputs,sha_file,COHORTS)

def dl(y,v):
    """Predeclared DL random effects, conventional unbiased bootstrap variance inputs."""
    y=np.asarray(y,dtype=np.float64);v=np.asarray(v,dtype=np.float64)
    require(len(y)==len(v) and len(y)>=2 and np.isfinite(y).all() and
            np.isfinite(v).all() and (v>0).all(),'DL_INPUTS')
    k=len(y);w=1/v;sw=float(w.sum());mean_fe=float(np.dot(w,y)/sw)
    se_fe=math.sqrt(1/sw);q=float(np.dot(w,(y-mean_fe)**2))
    c=sw-float(np.dot(w,w))/sw
    require(c>0,'DL_DEGENERATE_C')
    tau2=max(0.,(q-(k-1))/c)
    wr=1/(v+tau2);mean_re=float(np.dot(wr,y)/wr.sum());se_re=math.sqrt(1/float(wr.sum()))
    z=float(norm.ppf(.975));i2=max(0.,(q-(k-1))/q)*100 if q>0 else 0.
    if k-2>=1:
        half=float(student_t.ppf(.975,df=k-2))*math.sqrt(tau2+se_re**2)
        pi_low,pi_high=mean_re-half,mean_re+half
    else:pi_low=pi_high=None
    return dict(k=k,pooled_E=mean_re,ci_low_95=mean_re-z*se_re,ci_high_95=mean_re+z*se_re,
                tau2=tau2,I2_percent=i2,Q=q,df_Q=k-1,
                prediction_low_95=pi_low,prediction_high_95=pi_high,
                prediction_df=k-2 if k-2>=1 else None,
                fixed_effect_E=mean_fe,fixed_ci_low_95=mean_fe-z*se_fe,
                fixed_ci_high_95=mean_fe+z*se_fe,
                weights_fixed=(w/sw).tolist(),weights_random=(wr/wr.sum()).tolist(),
                h2_ci_excludes_zero=bool(mean_re-z*se_re>0 or mean_re+z*se_re<0))

def E_row(root,cohort):
    out=root/'outputs/T09'
    prefix=('' if cohort=='LSAS' else cohort.lower()+'_')
    directory=root/'outputs/T05' if cohort=='LSAS' else out
    p=read_csv(directory/(prefix+'primary_endpoint.csv'),('model','metric','point_estimate'))
    recs=[x for x in p if x['model']=='M3' and x['metric']=='M3.E']
    require(len(recs)==1,'M3_E_POINT_ROW '+cohort)
    value=float(recs[0]['point_estimate']);require(math.isfinite(value),'POINT_E_NONFINITE '+cohort)
    b=read_csv(directory/(prefix+'bootstrap_replicates_m3.csv'),('replicate','status','E'))
    require(len(b)==2000 and len({r['replicate'] for r in b})==2000,'BOOTSTRAP_B_COUNT '+cohort)
    valid=[float(x['E']) for x in b if x['status']=='VALID']
    require(len(valid)>=1980 and len(valid)>1,'BOOTSTRAP_MORE_THAN_ONE_PERCENT_INVALID '+cohort)
    require(all(math.isfinite(x) for x in valid),'BOOTSTRAP_E_NONFINITE '+cohort)
    variance=float(np.var(np.asarray(valid,dtype=np.float64),ddof=1))
    require(math.isfinite(variance) and variance>0,'BOOTSTRAP_VARIANCE_NONPOSITIVE '+cohort)
    return dict(cohort=cohort,E=value,variance=variance,standard_error=math.sqrt(variance),
                bootstrap_requested=len(b),bootstrap_valid=len(valid),bootstrap_invalid=len(b)-len(valid),
                source_endpoint=(directory/(prefix+'primary_endpoint.csv')).relative_to(root).as_posix(),
                source_bootstrap=(directory/(prefix+'bootstrap_replicates_m3.csv')).relative_to(root).as_posix())

def fmt(v):return 'NA' if v is None else (str(v) if isinstance(v,bool) else f'{v:.15g}' if isinstance(v,(float,np.floating)) else str(v))

def summary_bytes(name,rows,fit):
    r={k:fmt(v) for k,v in fit.items() if not k.startswith('weights_')}
    r['analysis']=name
    return csv_bytes(['analysis']+list(k for k in r if k!='analysis'),[r])

def forest_png(rows,fit):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.stats import norm
    z=norm.ppf(.975)
    fig,ax=plt.subplots(figsize=(7.2,3.6),dpi=150)
    n=len(rows)
    for i,x in enumerate(rows):
        yp=n-i;se=math.sqrt(x['variance'])
        ax.errorbar(x['E'],yp,xerr=z*se,fmt='s',color='black',capsize=2)
    ax.errorbar(fit['pooled_E'],0.7,
                xerr=[[fit['pooled_E']-fit['ci_low_95']],[fit['ci_high_95']-fit['pooled_E']]],
                fmt='D',color='black',capsize=3)
    ax.axvline(0,color='gray',linestyle='--',linewidth=1)
    ax.set_yticks([n-i for i in range(n)]+[0.7])
    ax.set_yticklabels([r['cohort'] for r in rows]+['Pooled RE'])
    ax.set_ylim(0.2,n+0.7)
    ax.set_xlabel('M3 E (Brier improvement contrast)')
    ax.set_title('A6 H2: DerSimonian–Laird random-effects pooling')
    fig.tight_layout()
    bio=io.BytesIO();fig.savefig(bio,format='png',dpi=150,metadata={'Software':'T09 matplotlib'})
    plt.close(fig);return bio.getvalue()

def run(project,verify_only=False):
    root=root_path(project);lock=receipt(root)
    rows=[E_row(root,c) for c in ('LSAS','SPH','GEORGIA')]
    full=dl([r['E'] for r in rows],[r['variance'] for r in rows])
    sensitivity=dl([r['E'] for r in rows[:2]],[r['variance'] for r in rows[:2]])
    out=root/'outputs/T09'
    forest=[]
    for i,r in enumerate(rows):
        forest.append({**r,'random_effect_weight':full['weights_random'][i],
                       'fixed_effect_weight':full['weights_fixed'][i]})
    forest.append(dict(cohort='POOLED_RANDOM_EFFECT',E=full['pooled_E'],variance='NA',
                       standard_error='NA',ci_low_95=full['ci_low_95'],ci_high_95=full['ci_high_95'],
                       random_effect_weight='NA',fixed_effect_weight='NA'))
    forest_fields=['cohort','E','variance','standard_error','bootstrap_requested','bootstrap_valid',
                   'bootstrap_invalid','random_effect_weight','fixed_effect_weight','source_endpoint',
                   'source_bootstrap','ci_low_95','ci_high_95']
    clean=[{k:fmt(r.get(k)) for k in forest_fields} for r in forest]
    blobs={'h2_pooled.csv':summary_bytes('LSAS_SPH_GEORGIA',rows,full),
           'h2_sensitivity.csv':summary_bytes('LSAS_SPH_ONLY',rows[:2],sensitivity),
           'h2_forest_data.csv':csv_bytes(forest_fields,clean),
           'h2_forest.png':forest_png(rows,full)}
    for name,content in sorted(blobs.items()):
        status=stable_write(out/name,content,verify_only=verify_only)
        print(f'T09_H2_FILE={name} status={status} sha256={sha_file(out/name)}',flush=True)
    require(checksum_inputs(root)==lock['hashes'],'FROZEN_DRIFT_AFTER_POOL')
    print('T09_H2_'+('IDENTICAL_PASS' if verify_only else 'PASS')+
          f' K=3 RE_E={full["pooled_E"]:.12g} CI=[{full["ci_low_95"]:.12g},{full["ci_high_95"]:.12g}]'+
          f' TAU2={full["tau2"]:.12g} I2_PERCENT={full["I2_percent"]:.12g}'+
          ' H2_CI_EXCLUDES_ZERO='+str(full['h2_ci_excludes_zero']).upper(),flush=True)
    return full,sensitivity

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',required=True)
    p.add_argument('--verify-only',action='store_true');a=p.parse_args()
    try:run(a.project_root,a.verify_only)
    except Exception as e:print('T09_POOL_FAIL='+str(e),file=sys.stderr,flush=True);traceback.print_exc();sys.exit(2)
