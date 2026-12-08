"""NCHU_5090_A03 T07b corrective; strictly local data, no models/splits/network."""
from __future__ import annotations
import argparse, collections, json, sys, traceback
from pathlib import Path
import yaml
from t07b_common import (PROJECT,T07_MANIFEST_SHA,csv_rows,csv_blob,json_blob,sha_file,
     frozen_manifest_gate,snapshot_frozen,emit_outputs,write_immutable)
from t07b_sph import (QC_COLS,probe_three,code_item_evidence,scan_all)
from t07b_analysis import (ELIG_COLS,DUP_COLS,DUR_COLS,SUM_COLS,all_t07_cinc,duplicate_sets,
     canonical_sph_rows,eligibility_summary,durations,qc_summary)
from t07b_mimic import (SELECT_COLS,SUM_COLS as MIMIC_SUM_COLS,run_selection)

def config(root):
 p=root/'configs/t07b.yaml'
 c=yaml.safe_load(p.read_text('utf-8'))
 if c.get('project_id')!=PROJECT or c.get('task_id')!='T07b':raise RuntimeError('T07B_CONFIG_ID_MISMATCH')
 if c.get('network_downloads')!='FORBIDDEN' or c.get('models')!='FORBIDDEN' or c.get('splits')!='FORBIDDEN':
  raise RuntimeError('T07B_FORBIDDEN_OPERATION_CONFIG')
 if c.get('frozen_t07_manifest_sha256')!=T07_MANIFEST_SHA:raise RuntimeError('T07B_T07_HASH_PIN_MISMATCH')
 if c.get('sph',{}).get('source_fs_hz')!=500 or c.get('sph',{}).get('probe_records')!=3:
  raise RuntimeError('T07B_SPH_PROTOCOL_CHANGE')
 return c

def discovery_files(root):
 discovery=json.loads((root/'outputs/T07/source_discovery.json').read_text('utf-8'))
 sources={}
 for key in ('SPH','CinC2021','MIMIC_IV_ECG'):
  if key not in discovery:raise RuntimeError('T07B_T07_DISCOVERY_MISSING '+key)
  src=discovery[key]
  if len(src['files'])!=len({x['rel'] for x in src['files']}):
   raise RuntimeError('T07B_DISCOVERY_DUPLICATE_FILE')
  sources[key]=src['files']
 return sources

def check_source(raw,source,checks,required):
 indexed={r['rel']:r for r in checks}
 files={f['name']:f for f in source}
 for name in required:
  if name not in files:raise RuntimeError('T07B_SOURCE_DISCOVERY_NOT_FOUND '+name)
  obj=files[name];p=raw/obj['rel'];entry=indexed.get(obj['rel'])
  if p.is_symlink() or not p.is_file():raise RuntimeError('T07B_RAW_SOURCE_MISSING '+str(p))
  if entry is None or sha_file(p)!=entry['sha256']:
   raise RuntimeError('T07B_RAW_SOURCE_CHECKSUM_MISMATCH '+name)
  print('T07B_METADATA_HASH_PASS='+name+' sha256='+entry['sha256'],flush=True)
 return files

def report_text(status,counts,probes,source_code,stats,mimic,receipts,deliverables,errors):
 n=counts['N_records'];u=counts['unreadable']
 lines=['# NCHU_5090_A03-T07b | Neutral corrective technical report','',
        (f'STATUS: {status}; SPH_UNREADABLE_PROBED=3/3; SPH_TOTAL_UNREADABLE=NOT_ASSESSED'
         if status=='STOP_SPH_PROBE_ALL_UNREADABLE' else
         f'STATUS: {status}; SPH_UNREADABLE={u}/{n}'),
        '','## Scope and provenance','',
        '- SPH HDF5 raw-signal structure, QC, duplicates and source-defined native duration.',
        '- MIMIC metadata-only earliest timestamp selection; no waveform loading.',
        '- Download operations: NONE. Model operations: NONE. Split operations: NONE.',
        '- Frozen T07 output manifest SHA256: '+receipts['T07']['manifest_sha256'],
        '','## SPH HDF5 source inspection','',
        '- Three recorded HDF5 structure probes in `sph_hdf5_probes.json`.',
        '- SPH code item evidence in `sph_code_item_evidence.json`.',
        '- Exact keys, dataset shapes, dtype, attributes and observed axis are preserved in the probe JSON.',
        '- No gain or unit conversion is applied. Without an HDF5 unit/gain declaration: `UNITS_NOT_DOCUMENTED`.',
        '- Lead order is only assessed if the source file contains explicit lead names.',
        '- T03 numerical QC proxies: raw-unit std < 1e-6, combined min/max fraction >= 0.01; unknown raw units are not described as physical units.',
        '- SHA-256 T01 comparison is valid only for integer digital arrays; floating HDF5 arrays retain a separately namespaced raw-array hash.',
        '','## SPH signal QC counts','',
        '| N | Readable | Unreadable | NaN records | Flat-lead records | Clipping records |',
        '|---:|---:|---:|---:|---:|---:|',
        f'| {n} | {counts["readable"]} | {u} | {counts["n_nan_records"]} | {counts["n_flat_lead_records"]} | {counts["n_clipping_records"]} |',
        '','## Duplicate/duration/eligibility', '',
        '- Duplicate audit counts (without exclusions): '+json.dumps(stats,sort_keys=True),
        '- SPH and Georgia native-duration and T07-format eligibility outputs are listed below.',
        '','## MIMIC metadata-only subject selection','',
        '- Selection: earliest machine `ecg_time` per subject; ties resolved by smallest numeric `study_id`.',
        '- Subjects with missing timestamp evidence are explicitly marked as incomplete, not claimed to have a verified earliest ECG.',
        '- MIMIC machine reports retain T07 `MACHINE_LABEL` classifications; no label recalibration.',
        '- Waveform file size evidence: '+str(mimic.get('selected_waveform_total_bytes_status','NOT_EVALUATED'))+'.',
        '- SHA256SUMS provides digest lines, not reliable waveform byte lengths; missing bytes are reported as NOT_AVAILABLE.',
        '','## Frozen input receipts','',
        '```json',json.dumps(receipts,sort_keys=True,indent=2),'```',
        '','## Errors and gate findings','']
 if errors:
  for e in errors[:3]:lines += ['','### '+e.get('record_id','UNKNOWN'),'','```text',e.get('traceback',e.get('error','')),'```']
 else:lines+=['','- No SPH read-error traces were encountered.']
 lines+=['','## Deliverable checklist','']
 for name in sorted(deliverables):lines.append('- [x] `outputs/T07b/'+name+'`')
 lines+=['- [x] `outputs/T07b/MANIFEST.sha256`','- [x] `reports/NCHU_5090_A03-T07b_REPORT.md`',
         '- [x] `configs/t07b.yaml`','- [x] `src/t07b_*.py`','- [x] `tests/test_t07b_*.py`',
         '- [x] `logs/NCHU_5090_A03-T07b_<timestamp>.log`','']
 return ('\n'.join(lines)).encode('utf-8')

def run(project_root,fresh=False):
 root=Path(project_root).resolve()
 print('PROJECT_ID=NCHU_5090_A03 TASK_ID=T07b MODE='+('FRESH' if fresh else 'CORRECTIVE'),flush=True)
 cfg=config(root)
 receipts=frozen_manifest_gate(root);snap=snapshot_frozen(root)
 if not (root.parent/'Shared_Data/raw').is_dir():raise RuntimeError('T07B_SHARED_RAW_MISSING')
 raw=root.parent/'Shared_Data/raw'
 src=discovery_files(root)
 checks=list(csv_rows(root/'outputs/T07/download_checksums.csv'))
 sphfiles=check_source(raw,src['SPH'],checks,['code.csv','metadata.csv'])
 mfiles=check_source(raw,src['MIMIC_IV_ECG'],checks,['record_list.csv','machine_measurements.csv','SHA256SUMS.txt'])
 labs=list(csv_rows(root/'outputs/T07/labels_sph.csv'))
 n_expected=cfg['sph']['expected_records']
 if len(labs)!=n_expected or len({x['record_id'] for x in labs})!=len(labs):
  raise RuntimeError('T07B_SPH_FROZEN_LABEL_RECORD_SET_MISMATCH')
 record_root=raw/'SPH_figshare_5779802_v1/extracted_records'
 if not record_root.is_dir():raise RuntimeError('T07B_SPH_EXTRACTED_RECORDS_MISSING')
 code_evidence=code_item_evidence(src['SPH'],raw)
 probes=probe_three(labs,record_root)
 for index,probe in enumerate(probes,1):
  print('T07B_SPH_HDF5_PROBE_'+str(index)+'='+json.dumps(probe,ensure_ascii=False,sort_keys=True),flush=True)
 blobs={'sph_hdf5_probes.json':json_blob(probes),'sph_code_item_evidence.json':json_blob(code_evidence)}
 if all(x.get('read_status')!='OK' for x in probes):
  err=[{'record_id':x['file'],'error':x['error'],'traceback':x['traceback']} for x in probes]
  status='STOP_SPH_PROBE_ALL_UNREADABLE'
  counts={'N_records':'NOT_ASSESSED_TOTAL_25770_EXPECTED','readable':0,'unreadable':'AT_LEAST_3_OF_3_PROBED_TOTAL_NOT_ASSESSED','n_nan_records':'NOT_ASSESSED',
          'n_flat_lead_records':'NOT_ASSESSED','n_clipping_records':'NOT_ASSESSED'}
  # Stop report is deterministic and has 3 source-specific traces. No PASS emitted.
  emit_outputs(root,blobs,fresh)
  report=report_text(status,counts,probes,code_evidence,{}, {}, receipts,blobs,err)
  write_immutable(root/'reports/NCHU_5090_A03-T07b_REPORT.md',report,fresh)
  print('T07B_STOP_REPORT_CREATED reason=THREE_SPH_HDF5_PROBES_FAILED',flush=True)
  raise RuntimeError('T07B_SPH_PROBE_UNREADABLE_3_OF_3')
 qc,errors=scan_all(labs,record_root,probes)
 count=qc_summary(qc)[0]
 if count['readable']/len(qc)<float(cfg['sph']['min_readable_fraction']):
  status='STOP_SPH_READABLE_BELOW_99_PERCENT'
  blobs.update({'sph_signal_qc.csv':csv_blob(QC_COLS,qc),'sph_qc_summary.csv':csv_blob(SUM_COLS,[count]),
                'sph_read_errors.json':json_blob(errors)})
  emit_outputs(root,blobs,fresh)
  report=report_text(status,count,probes,code_evidence,{}, {}, receipts,blobs,errors)
  write_immutable(root/'reports/NCHU_5090_A03-T07b_REPORT.md',report,fresh)
  print('T07B_STOP_REPORT_CREATED reason=READABILITY_BELOW_99_PERCENT',flush=True)
  raise RuntimeError('T07B_SPH_READABILITY_GATE_FAIL unreadable='+str(count['unreadable']))
 cinc=all_t07_cinc(root)
 prior=list(csv_rows(root/'outputs/T01/raw_signal_sha256.csv'))
 dup,bad,dupstats=duplicate_sets(qc,cinc,prior)
 revised=canonical_sph_rows(qc,labs)
 georgia=[x for x in cinc if x['dataset']=='CinC_georgia']
 eligibility,keep=eligibility_summary(revised+georgia,bad)
 duration=durations(revised,georgia,keep)
 mimic,msumm=run_selection(root,raw,src['MIMIC_IV_ECG'])
 blobs.update({
   'sph_signal_qc.csv':csv_blob(QC_COLS,qc),
   'sph_qc_summary.csv':csv_blob(SUM_COLS,[count]),
   'sph_read_errors.json':json_blob(errors),
   'duplicate_exact_groups.csv':csv_blob(DUP_COLS,dup),
   'duplicate_summary.json':json_blob(dupstats),
   'native_duration_fs.csv':csv_blob(DUR_COLS,duration),
   'eligibility_corrected_sph_georgia.csv':csv_blob(ELIG_COLS,eligibility),
   'mimic_earliest_by_subject.csv':csv_blob(SELECT_COLS,mimic),
   'mimic_subject_selection_summary.csv':csv_blob(MIMIC_SUM_COLS,msumm)})
 if count['readable']+count['unreadable']!=n_expected:raise RuntimeError('T07B_SPH_COUNTS_SUM_FAIL')
 if sum(int(x[k]) for x in msumm for k in ('AF_only','AFL_only','both','neither','unreadable')) != len(mimic):
  raise RuntimeError('T07B_MIMIC_COUNTS_SUM_FAIL')
 print('T07B_COUNTS_SUM_TO_N=PASS SPH='+str(n_expected)+' MIMIC_subjects='+str(len(mimic)),flush=True)
 manifestsha=emit_outputs(root,blobs,fresh)
 status='TASK_PASS_SPH_READABLE='+str(count['readable'])+'_SPH_UNREADABLE='+str(count['unreadable'])
 report=report_text(status,count,probes,code_evidence,dupstats,msumm[0],receipts,blobs,errors)
 write_immutable(root/'reports/NCHU_5090_A03-T07b_REPORT.md',report,fresh)
 print('T07B_REPORT_SHA256='+sha_file(root/'reports/NCHU_5090_A03-T07b_REPORT.md'),flush=True)
 if frozen_manifest_gate(root)!=receipts or snapshot_frozen(root)!=snap:raise RuntimeError('T07B_FROZEN_CHANGED')
 print('T07B_FROZEN_UNCHANGED=YES',flush=True)
 if fresh:print('T07B_FRESH_DETERMINISM_PASS',flush=True)
 else:print('T07B_CORRECTIVE_AUDIT_COMPLETE unreadable='+str(count['unreadable'])+' manifest='+manifestsha,flush=True)
 return 0

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--project-root',required=True);ap.add_argument('--fresh',action='store_true')
 args=ap.parse_args()
 try:sys.exit(run(args.project_root,args.fresh))
 except Exception as e:
  print('T07B_TASK_FAIL='+type(e).__name__+': '+str(e),flush=True)
  traceback.print_exc();sys.exit(2)
