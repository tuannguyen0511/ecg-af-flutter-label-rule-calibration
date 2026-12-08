# AMENDMENT A8 · Second training source (CPSC 2018 + CPSC-Extra) · NCHU_5090_A03

Status: **APPROVED by Tuan 2026-11-25** ("cứ tiến hành hết", after the Director proposed a second training source to
answer the generalisability question). Must be frozen before T12 opens the MIMIC test split.
Anything not specified here is not analysed.

## 1. Rationale

All A1–A7 results use one source (PTB-XL, Germany). A8 asks whether E > 0 also holds for a model trained on a
different source (China, multi-hospital), using the same targets. If it does, the finding is not a PTB-XL artefact.

## 2. Source data

- CinC 2021 `cpsc_2018` and `cpsc_2018_extra` (already downloaded in T07; CC BY 4.0). These are not targets anywhere
  (excluded in A6 for lack of AFL).
- Eligibility as A6 §2, with record as the unit (no patient IDs): readable; 12 leads; 500 Hz; ≥ 10 s; age ≥ 18;
  exclusion of every member of an exact-duplicate group, within CPSC and across T01/T07/T07b hashes.
  Expected from T07: about 9,489 records, AF about 1,168, AFL 46.
- Split by hash: SHA-256("A03-A8-CPSC-v1" + record_id), stratified by AF label. 80 % train, 10 % validation (model
  selection and Youden threshold), 10 % internal test (reported once).

## 3. Model

- Architecture xresnet1d101 (same port as M3).
- Training recipe identical to T04 M3: lr grid {1e-3, 3e-4}, early stopping with patience 5, max 40 epochs, seed
  20261120.
- Outputs: AFIB, plus AFLT for record only (46 AFL records, so the AFLT head is unreliable and is not used).
- Preprocessing: A6 §4. First 10 s, float32. The per-lead z-score is fit on the CPSC train split. It replaces the
  PTB-XL scaler **for this model only**.
- Name: **M3-CPSC**. Optional, if GPU time allows: the P3 architectures trained on CPSC (named with the -CPSC suffix).

## 4. Analyses

| Target | Role | Analysis |
|---|---|---|
| MIMIC (test sealed) | **pre-registered secondary**, decided before opening | A5 §3 E with CI; H3 diagnostic (A7 §3) |
| LSAS-A4, SPH, Georgia (tests opened earlier for M1–M3) | secondary, disclosed | A5 §3 E with CI; random-effects pooling as A6 §7 (k = 3) |

A8 adds no new confirmatory claim. In the paper, the result answers "source dependence" as a pre-registered
secondary analysis.

## 5. Sequence

Executed inside T11 (addendum S2): split, training, and calibration-set scoring only. Test-split scoring of all
cohorts happens in T12, under the same FREEZE as A7.
