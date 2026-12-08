# AMENDMENT A7 · Robustness, MIMIC confirmatory arm, pre-deployment diagnostic · NCHU_5090_A03

Status: **APPROVED by Tuan 2026-11-25** (proposed by Director the same day; improvement programme and MIMIC waveform
download approved earlier that day).
Basis: `reports/NCHU_5090_A03-DIRECTOR_IMPROVEMENT_PLAN_20261125.md`, `reports/NCHU_5090_A03-P1_MECHANISM_NOTE_20261125.md`.
A1–A6 and all frozen results are unchanged. Anything not specified here is not analysed.

## 1. Disclosure (to be stated in the paper)

LSAS, SPH and Georgia test sets were opened once for M1–M3 (T05, T09). In those cohorts, every A7 analysis below is
**secondary** (P3) or **exploratory** (P2, P1 checks). The **only new confirmatory tests** are on the sealed
MIMIC-IV-ECG test split.

## 2. P4 — MIMIC-IV-ECG arm (MACHINE_LABEL)

- Data: waveforms of the 161,352 earliest-per-subject records selected in T07b (`outputs/T07b/mimic_earliest_by_subject.csv`).
  Licence ODbL 1.0. Register the dataset in DATA_SOURCE_REGISTRY.
- Eligibility, in order: readable; 12 leads; 500 Hz; ≥ 10 s; exclusion of every member of an exact-duplicate group
  (within MIMIC and against T01/T07 hashes). No age rule (age not released; declared).
- Labels: T07 regex (y_AF, y_ALL). Records with an ambiguous token are excluded (6 records in T07).
- Preprocessing, models, thresholds, split rule (salt "A03-EXT-MIMIC-v1"), and analysis: exactly as A6 §4–§6.
- **H1-MIMIC (confirmatory):** the 95 % bootstrap CI of M3 E excludes 0.
- MIMIC is not pooled into H2 (different label source). Report it next to the H2 forest plot.

## 3. P6 — pre-deployment diagnostic (H3, confirmatory on MIMIC)

- Estimator (calibration set only): 5-fold cross-fitted E. Folds are stratified by y_ALL (rng
  `default_rng(20261126)`). In each fold, fit both recalibrations and the null on 4/5 of the data and compute E on the
  held-out 1/5. Ê_cf is the mean over the 5 folds. Its uncertainty comes from 2,000 bootstrap resamples of the
  calibration set (refitting the folds each time; rng `default_rng(20261127)`), as a percentile 95 % interval.
- Ê_cf and its interval are computed and written to the T11 FREEZE file **before** the MIMIC test split is opened.
- **H3 (confirmatory):** the MIMIC test point estimate of E (M3) lies inside the pre-computed 95 % interval of Ê_cf.
- Secondary: the same diagnostic for M1, M2 and the P3 models on MIMIC. For LSAS, SPH and Georgia it is reported as
  exploratory (their tests are already open).

### 3.1 AMENDMENT A7.1 — H3 criterion corrected (APPROVED by Tuan 2026-11-25; proposed by Director the same day)
Basis: `reports/NCHU_5090_A03-DIRECTOR_ASSESSMENT_T10A_20261125.md` §4. The simulation showed that comparing the test E
with an interval for Ê_cf alone under-covers, because the test E has its own sampling variance. No MIMIC output
exists when this amendment is written. It replaces the H3 criterion in §3; the estimator Ê_cf is unchanged.
- Before opening (T11C): Ê_cf and V_cf = bootstrap variance of Ê_cf (2,000 calibration resamples, as §3).
- After opening (T12): V_test = bootstrap variance of the MIMIC test E from the A5 bootstrap (B = 2,000).
- z = (E_test − Ê_cf) / sqrt(V_cf + V_test). The sum of the two variances is conservative: it treats the two estimates
  as independent although they share the calibration data.
- **H3 confirmed if |z| ≤ 1.96 AND Ê_cf and E_test have the same sign.**
- Also report E_test/Ê_cf with a bootstrap CI, plus the simulation-based coverage of this rule.
- Support from T10A replicates: an interval that accounts for both sources of variance reaches about 0.92 coverage
  (fold-based SE, √2 inflation). The bootstrap variances used here are expected to be at least as wide.

## 4. P3 — source-model robustness (secondary)

- Models: **inception1d** and **resnet1d_wang**, from the pinned PTB-XL benchmark commit (cdbf4e66…). Ported to pure
  PyTorch as in E1, with a parameter-count check.
- Training is identical to M3 (T04): two outputs (AFIB, AFLT), folds 1–8 for training, fold 9 for selection
  (lr grid {1e-3, 3e-4}, early stopping with patience 5, max 40 epochs, seed 20261120), Youden threshold on fold 9,
  and fold 10 reported once.
- Analyses (secondary, all four target cohorts): A5 §3 (P_model, P_null, E with bootstrap) and §5.2 (Brier
  differences against M3 in C1–C3). Rank reversal uses the A5 rule.
- Within this amendment, these models are scored on the LSAS/SPH/Georgia test sets for the first time. They count as
  pre-registered secondary analyses on previously opened test sets, and the paper says so.

## 5. P2 — clinical translation (exploratory on opened tests; secondary on MIMIC)

For each cohort, model and cell, on the test set:
- mean recalibrated risk among AFL_only records under C2 vs C3;
- calibration-in-the-large restricted to AF+AFL-positive records;
- number of AFL_only records below and above the locked raw-score threshold;
- net benefit of q_A vs q_L under y_ALL at probability thresholds 0.05, 0.10 and 0.20.

## 6. P5 — clinician re-read (descriptive)

- Sample: LSAS calibration and audit sets only, **no test-split records**. The groups are:
  - 50 × 164890007 in batches 01–10;
  - 50 × 164890007 in batches 13–18;
  - 50 × 164890007 in batches 19–21;
  - 25 × AF_only;
  - 25 × neither.
  The sample is drawn with a fixed seed (20261128) and shuffled.
- Each ECG is shown as a 12-lead plot with no metadata. The reader chooses one of: AF / AFL / other / uncertain.
  One cardiologist reads all records; a second reader is optional and, if used, the analysis adds Cohen's κ.
- Analysis: proportion of records read as AF and as AFL per group, with Wilson 95 % CI. This result decides whether
  the code-semantics finding is reported as OBSERVED or kept as INFERENCE.

## 7. Sequence

- **T10:** P1 simulation, P2 on frozen outputs, the P5 sample package, and the P7 reproducibility bundle. No new data.
- **T11:** MIMIC download and lock; split; calibration scoring with M1–M3; training and calibration scoring of the
  P3 models; Ê_cf for H3. Freeze. No test opening.
- **T12:** one-time MIMIC test opening, then A5 analysis, H1-MIMIC, H3, and P3 test scoring in all cohorts.
