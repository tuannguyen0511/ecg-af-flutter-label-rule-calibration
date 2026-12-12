# ECG AF/flutter label-rule calibration

This study examines probability calibration when an ECG classifier developed for atrial fibrillation (AF) is evaluated under an endpoint that also includes atrial flutter (AFL). The repository provides analysis code, protocol documents, aggregate results and manuscript figures. It does not provide a clinical diagnostic tool or adjudicated rhythm labels.

## Repository map

- `src/`: research and analysis code.
- `tests/`: synthetic and methodological tests.
- `configs/`: experimental configuration files.
- `plan/`: analysis protocol and amendments.
- `outputs/`: selected aggregate results and original provenance manifests.
- `manuscript_jbhi/`: figure-generation code and aggregate manuscript figures.

## Data access

Raw data, model weights, record-level scores, subject identifiers and clinician-reading materials are **not included**. Obtain data independently under their original terms:

- PTB-XL: https://physionet.org/content/ptb-xl/1.0.3/
- LSAS-ECG (Chapman-Shaoxing/Ningbo): https://physionet.org/content/ecg-arrhythmia/1.0.0/
- SPH (study-defined SPH cohort): https://doi.org/10.1038/s41597-022-01403-5 (see the data-availability statement and the SPH_figshare_5779802_v1 acquisition reference in the code). Do not substitute LSAS for SPH.
- PhysioNet/CinC Challenge 2021: https://physionet.org/content/challenge-2021/1.0.3/
- MIMIC-IV-ECG: https://physionet.org/content/mimic-iv-ecg/1.0/ (credentialed access required; comply with the data-use agreement).

## Reproduction from frozen outputs

Use the protocol and amendments in `plan/` and the configurations in `configs/` to identify the analysis definitions, seeds and environments. The paper's results follow the analysis-plan hashes and the original `outputs/*/MANIFEST.sha256` files. The release omits restricted or nonaggregate manifest members; their original hashes are provenance, not a claim that all members are included.

1. Clone the repository to a local project directory. Configure the documented data paths locally; `<PROJECT_ROOT>` denotes the local root, not a literal usable path. Review path placeholders in source/configuration before execution.
2. Inspect the aggregate CSV/JSON tables under `outputs/` and the original manifests. `RELEASE_MANIFEST.sha256` verifies the actual distributed files; `RELEASE_PROVENANCE.csv` identifies omitted and path-scrubbed original members.
3. To verify the A10 pooling from the released cohort-level inputs, inspect `outputs/T14/cohort_table_full_vs_intercept_only.csv`, `outputs/T14/pooled_leave_one_out.csv` and `src/t09_pool.py`. For a read-only numerical check of the released M3 result without LSAS, with NumPy and SciPy installed, run from the repository root:

   ```bash
   python -B -c "import sys,csv; sys.path.insert(0,'src'); from t09_pool import dl; r=[x for x in csv.DictReader(open('outputs/T14/cohort_table_full_vs_intercept_only.csv',encoding='utf-8')) if x['model']=='M3' and x['cohort'] in ('SPH','GEORGIA','MIMIC')]; assert len(r)==3; print(dl([float(x['E_full']) for x in r],[float(x['full_variance']) for x in r]))"
   ```

   The original T14 launcher requires additional frozen inputs and manifest members that are not distributed here. Do not bypass those integrity gates.
4. Run only synthetic tests that do not depend on omitted files, using the dependencies documented by the project. For a complete rerun, obtain the original data, rebuild the required inputs and environments using the protocol, and apply the frozen analysis and split definitions. Do not reopen a sealed test partition as a convenience for reproducing aggregate analyses.
5. `manuscript_jbhi/make_figures.py` regenerates Figs. 1 and 2 from the aggregate files in `outputs/T06/`, `outputs/T12A/`, `outputs/T12B/` and `outputs/T14/`; Fig. 2 additionally uses T13 values written in the script. Run `python manuscript_jbhi/make_figures.py` from the repository root to regenerate both figures. The partial repository is not a standalone end-to-end executable replication bundle.

## Licence

MIT for the original code and documentation distributed here, subject to existing third-party notices and source-data licences. No rights to the original ECG datasets or third-party model weights are granted.
