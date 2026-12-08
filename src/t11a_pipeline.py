"""Frozen model reuse, A6 reader adapter, and fallback-equivalence gate."""
import importlib,json
from pathlib import Path
from t11a_core import check,scope,safe,read,score_check

def get_pipeline():
    try:
        m=importlib.import_module('t08_extension')
        for name in ('gate','scope_guard','float32_first','qc','waveform','infer','SCORE_FIELDS'):
            check(hasattr(m,name),'T08_API_MISSING '+name)
        return m,'FROZEN_T08_IMPORT'
    except (ImportError,ModuleNotFoundError) as e:
        print('T11A_T08_IMPORT_UNAVAILABLE '+type(e).__name__+': '+str(e),flush=True)
        return importlib.import_module('t11a_fallback'),'A6_FALLBACK_REQUIRES_SPH20'

def load_models(root):
    import torch,numpy as np
    from t04_model import seed_all,import_upstream_xresnet
    check(torch.cuda.is_available(),'CUDA_NOT_AVAILABLE')
    seed_all(20261120);torch.use_deterministic_algorithms(True);torch.backends.cudnn.allow_tf32=False
    md=root/'models/T04';scaler=json.loads((md/'fold18_scaler.json').read_text(encoding='utf-8-sig'))
    check(scaler['fit_folds']==list(range(1,9)) and np.isfinite(scaler['mean']).all() and np.isfinite(scaler['sd']).all() and min(scaler['sd'])>0,'SCALER_INVALID')
    model=import_upstream_xresnet(root/'cache/T04/upstream/ecg_ptbxl_benchmarking');model.load_state_dict(torch.load(md/'m3.pt',map_location='cpu',weights_only=True),strict=True);model.to('cuda').eval()
    logistics={k:json.loads((md/(k.lower()+'.json')).read_text(encoding='utf-8-sig')) for k in ('M1','M2')}
    return model,scaler,logistics

def validate_fallback(root,shared_raw,pipeline):
    # Only the 20 deterministic calibration IDs may be read; all SPH test IDs
    # are explicitly forbidden in the copied T08 scope guard.
    splits=read(root/'outputs/T08/split_sph.csv',('record_id','split','category'))
    cal=sorted((r for r in splits if r['split']=='calibration'),key=lambda r:r['record_id']);test=[r for r in splits if r['split']=='test']
    check(len(cal)==12253 and len(test)==12256 and len({r['record_id'] for r in splits})==len(splits),'SPH_FALLBACK_SPLIT')
    refs={r['record_id']:r for r in read(root/'outputs/T08/scores_sph_calibration.csv',pipeline.SCORE_FIELDS)};check(set(refs)=={r['record_id'] for r in cal},'SPH_FALLBACK_REFERENCE_SCOPE')
    qc={r['record_id']:r for r in read(root/'outputs/T07b/sph_signal_qc.csv',('record_id','sha256_raw_array_v1'))}
    chosen=[dict(r,raw_hash=qc[r['record_id']]['sha256_raw_array_v1']) for r in cal[:20]];allowed={r['record_id'] for r in chosen};forbidden={r['record_id'] for r in test}
    check(len(allowed)==20 and not allowed&forbidden,'SPH_FALLBACK_TEST_BLOCK')
    model,scaler,logistics=load_models(root)
    pred,_=pipeline.infer(root,shared_raw,'SPH',chosen+test,model,'cuda',scaler,logistics);score_check(pred,allowed,forbidden)
    numeric=[k for k in pipeline.SCORE_FIELDS if k.endswith('_logit') or k.endswith('_probability')]
    errors=[abs(float(r[k])-float(refs[r['record_id']][k])) for r in pred for k in numeric]
    check(max(errors)<=1e-5,'A6_FALLBACK_SPH20_MISMATCH max_abs='+str(max(errors)))
    print(f'T11A_A6_FALLBACK_SPH20_PASS MAX_ABS={max(errors):.12g} SPH_TEST_OPENED=NO',flush=True)
    del model
    import torch
    torch.cuda.empty_cache()
    return {'mode':'A6_FALLBACK_REQUIRES_SPH20','sph_calibration_n':20,'max_abs_score_error':max(errors)}

def header_guard(stem,header):
    check(bool(header.file_name) and all(str(x)==stem.name+'.dat' for x in header.file_name),'HEADER_DATA_PATH_MISMATCH '+stem.name)

def calibration_waveform(r,ds,raw0,allowed,forbidden,*,raw,allcal,alltest,allowed_rows,hashes,pipeline,wfdb,checked_lead_order,canonical_digital_hash):
    """Adapter for T08's Georgia-style WFDB conversion; guard precedes all IO."""
    import numpy as np
    scope(r,allcal,alltest);scope(r,allowed,forbidden);pipeline.scope_guard(r,allowed,forbidden)
    rid=r['record_id'];check(ds=='MIMIC' and Path(raw0).resolve()==raw.resolve() and rid in allowed_rows,'ADAPTER_SCOPE')
    locked=allowed_rows[rid];check(r['waveform_path']==locked['waveform_path'],'LOCKED_PATH_MISMATCH')
    stem=safe(raw,locked['waveform_path']+'.hea').with_suffix('');h=wfdb.rdheader(str(stem));header_guard(stem,h)
    rec=wfdb.rdrecord(str(stem),physical=False);check(float(rec.fs)==500 and int(rec.n_sig)==12 and int(rec.sig_len)>=5000,'RUNTIME_HEADER')
    check(canonical_digital_hash(rec.d_signal)==hashes[rid]['digital_hash'],'RUNTIME_DIGITAL_HASH_MISMATCH')
    idx=checked_lead_order(rec.sig_name);gains=pipeline.float32_first(np.asarray(rec.adc_gain)[idx]);check(np.isfinite(gains).all() and np.all(gains!=0),'GAIN_INVALID')
    physical=wfdb.rdrecord(str(stem),physical=True,sampto=5000,return_res=32)
    x=pipeline.float32_first(physical.p_signal[:,idx]);units=[str(physical.units[j]).strip().lower().replace('μ','u').replace('µ','u') for j in idx]
    factors={'mv':1.,'uv':0.001,'v':1000.};check(all(u in factors for u in units),'UNKNOWN_UNIT');x*=pipeline.float32_first([factors[u] for u in units]);check(x.dtype==np.float32 and x.shape==(5000,12),'FLOAT32_SHAPE');return x.copy()
