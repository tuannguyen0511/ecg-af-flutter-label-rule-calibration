# AMENDMENT A5 · Analysis specification · NCHU_5090_A03

Status: APPROVED by Tuan 2026-11-21 (with one-time LSAS test opening). Proposed by Director 2026-11-20.
Basis: `reports/NCHU_5090_A03-G1_DIRECTOR_ASSESSMENT_T04_20261120.md`.
Short version also in `plan/03_Ke_hoach_ECG_12_chuyen_dao.md` (bullet "AMENDMENT A5", line ~57).
**This file is the authoritative, complete A5 specification for T05.** If anything here conflicts with the plan
bullet, this file wins. Anything not specified here is NOT to be analysed; send a Director handoff instead.

## 0. Fixed inputs (unchanged from T04)

- Models M1, M2, M3: `models/T04/*`, `configs/t04_models.yaml`, preprocessing as T04. No retraining.
- Score per model = the raw AF logit (`Mk_AF_logit`). M3 AFLT output is not used in A5.
- Locked raw-score thresholds: `configs/t04_models.yaml` (`mk_threshold_logit`).
- Sets: A4 calibration (4,895) and A4 test (4,895) from `outputs/T04/a4_split_manifest.csv` (`split_a4`).
- Labels per record: y_AF = `af_rule_AF`; y_ALL = `af_rule_AFAFL`. Unit of analysis = record = person (A2, A4).

## 1. Recalibration (fit on calibration set only)

- For rule r in {AF, ALL}: unpenalised logistic regression y_r ~ 1 + s, s = raw AF logit of the model.
  Implementation: sklearn `LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000, tol=1e-10)`.
  Gives recalibrated probability q_r(s) = sigmoid(a_r + b_r·s).
- Null (prevalence only): q0_r = mean(y_r) on calibration (intercept-only logistic; closed form).
- Sensitivity variant "intercept-only recalibration": y_r ~ 1 + offset(s) (slope fixed at 1).

## 2. Four cells and Brier

Brier(q, y) = mean over test records of (q − y)².
Cells (calibration rule → test rule): C1 AF→AF, C2 AF→ALL, C3 ALL→ALL, C4 ALL→AF.
Cell value = Brier(q_cal-rule(s_test), y_test-rule).

## 3. Primary endpoint (M3)

- P_model = Brier(q_AF, y_ALL) − Brier(q_ALL, y_ALL)  [C2 − C3]
- P_null  = Brier(q0_AF, y_ALL) − Brier(q0_ALL, y_ALL), same records.
- **E = P_model − P_null.** Also report E / P_null.
- Confirmatory decision: two-sided 95 % percentile bootstrap CI of E excludes 0 → CONFIRMED. No other test is
  confirmatory.

## 4. Bootstrap

- B = 2,000. RNG: `numpy.random.default_rng(20261120)`, one generator used sequentially for all replicates.
- Each replicate: draw calibration indices (n = 4,895, with replacement) and test indices (n = 4,895, with
  replacement), independently; refit all recalibrations (model and null) on the resampled calibration set;
  compute every quantity on the resampled test set. Same replicate indices for all models and all quantities.
- CI = 2.5th and 97.5th percentiles (numpy `percentile`, method "linear").
- Replicates where a fit fails or a class is absent: record, exclude, report the count. If > 1 % fail, stop and report.
- Point estimates on the original (non-resampled) data.

## 5. Secondary analyses (pre-specified, effect + CI only, no confirmatory claims)

1. M1 and M2: same P_model, P_null, E as Section 3.
2. Between-model Brier difference D_k = Brier(M3) − Brier(Mk), k = 1, 2, in cells C1, C2 and C3, with CI.
   Rank reversal is stated only if the CI of D_k lies entirely on opposite sides of 0 in C1 and in C2.
3. Per cell and model: calibration intercept and slope on test (logistic regression of y on logit(q):
   slope = coefficient; intercept = intercept of y ~ 1 + offset(logit(q))), AUPRC (sklearn
   `average_precision_score` on s), sensitivity and specificity at the locked raw-score threshold, and number of
   AFL_only test records classified positive / negative at that threshold.
4. Intercept-only recalibration variant (Section 1) for Sections 3 and 5.1.
5. Source-only: q = raw model probability `Mk_AF_probability` (no recalibration); Brier vs y_AF and vs y_ALL on test.
6. Label budgets: for n in {50, 100, 200, 500}, 200 repeats each, draw n calibration records without replacement
   (simple random, RNG `default_rng(20261121)`), fit Section 1, compute M3 P_model and E on the full original
   test set. Report mean, 2.5th, 97.5th percentiles; count repeats with a class absent (skipped).
7. v1 consistency check (M3, raw probability p): formula ΔBrier = (1/N_test)·Σ_{AFL_only test}(1 − 2p) vs
   observed Brier(p, y_ALL) − Brier(p, y_AF). Report both and the absolute difference.
8. Exploratory: Sections 3 and 5.2 by sex (Male / Female), point + CI from the same bootstrap replicates.

## 6. Figures

Calibration plot per cell for M3: 10 equal-count bins of q on test, mean q vs observed rate, with data CSV.

## 7. Outputs (names fixed)

`primary_endpoint.csv`, `bootstrap_replicates_m3.csv`, `secondary_models_endpoint.csv`,
`between_model_brier.csv`, `cell_metrics.csv`, `intercept_only_variant.csv`, `source_only.csv`,
`label_budget.csv`, `v1_consistency.csv`, `sex_subgroups_exploratory.csv`, `calibration_plot_m3_*.png` + `.csv`,
`FREEZE_RECEIPT.txt`, `MANIFEST.sha256`.
