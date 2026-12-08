# AMENDMENT A6 · Multi-cohort extension specification · NCHU_5090_A03

Status: **APPROVED by Tuan 2026-11-25** (proposed by Director the same day). MIMIC waveform download not yet approved. Replaces
`plan/04_Protocol_mo_rong_da_cohort_DRAFT.md`. Basis: `reports/NCHU_5090_A03-DIRECTOR_ASSESSMENT_T07_20261125.md`,
`reports/NCHU_5090_A03-DIRECTOR_ASSESSMENT_T07b_LIT03_20261125.md`.
Pilot results (A1–A5, LSAS) are frozen and are not re-analysed. Anything not specified here is not analysed.

## 1. Cohorts

| Cohort | Role | Label source | Unit |
|---|---|---|---|
| LSAS batches 01–10 (pilot, T05) | confirmatory, already done | clinician, SNOMED | person |
| SPH (Shandong) | confirmatory | clinician, AHA statements 50 / 51 | person (patient ID) |
| CinC 2021 Georgia | confirmatory | clinician, SNOMED 164889003 / 164890007 | record (no patient ID; limitation) |
| MIMIC-IV-ECG v1.0 | secondary, MACHINE_LABEL arm, not pooled | machine report text (T07 regex) | subject (earliest ECG) |

Excluded: CPSC2018 (0 AFL), CPSC-Extra (< 30 AFL per split), CinC Chapman-Shaoxing/Ningbo (same origin as LSAS).

## 2. Eligibility (applied in this order; report a flow table)

1. Readable signal, 12 leads, fs = 500 Hz (stop and report if any other fs appears), native duration ≥ 10 s.
2. Age ≥ 18 (SPH, Georgia). MIMIC: age not released → no age rule (declared deviation from A3).
3. Exact-duplicate waveforms: exclude **all** members of every exact-duplicate group (A2 rule), using T07/T07b
   groups.
4. One ECG per person: SPH smallest `record_id` per `patient_id`; MIMIC earliest `ecg_time` per subject (T07b);
   Georgia: record level.

## 3. Labels

y_AF = AF code present; y_ALL = AF or AFL code present (records with both count as positive under both rules).
SPH: AHA primary or secondary statement 50 (AF), 51 (AFL). Georgia: #Dx codes. MIMIC: T07 regex, MACHINE_LABEL.

## 4. Preprocessing (identical to T04 except as stated)

- Cast to float32 **before** any arithmetic (SPH stored as float16).
- Units: SPH mV (descriptor); Georgia and MIMIC WFDB physical units.
- First 10 s (samples 0–4,999) of each record; no other cropping or resampling.
- Lead names matched case-insensitively to I, II, III, aVR, aVL, aVF, V1–V6; SPH order from descriptor.
- Per-lead median removal; z-score with the frozen PTB-XL folds 1–8 scaler (`models/T04/fold18_scaler.json`).
- QC counts (float32): NaN, flat lead, clipping (T03 definitions). No QC-based exclusion.

## 5. Split per cohort

50/50 calibration/test, stratified by category (AF_only, AFL_only, both, neither); within stratum sort by
SHA-256("A03-EXT-<COHORT>-v1" + record_id), first floor(n/2) → calibration. Gate: ≥ 30 AFL-positive in each split,
else the cohort is reported descriptively only.

## 6. Models and analysis per cohort

Frozen T04 models M1–M3, thresholds and preprocessing; no retraining. Analysis per cohort exactly as
`plan/AMENDMENT_A5_ANALYSIS_SPEC.md` Sections 1–6 (same seeds, B = 2,000, same secondary list; sex subgroups
exploratory where sex is available). Each cohort gets its own FREEZE_RECEIPT and a one-time test opening.

## 7. Hypotheses

- **H1 (per cohort, SPH and Georgia):** 95 % bootstrap CI of M3 E excludes 0.
- **H2 (pooled, primary conclusion of the extension):** random-effects (DerSimonian–Laird) inverse-variance pooling
  of M3 E over LSAS, SPH, Georgia; per-cohort variance = variance of the 2,000 bootstrap E replicates.
  Confirmed if the pooled 95 % CI excludes 0. Report τ², I², and prediction interval.
- Sensitivity (pre-specified): H2 without Georgia (record-level unit).
- Secondary: MIMIC machine-label E (not pooled); E vs AFL share across cohorts (descriptive only, < 5 cohorts).
- Multiplicity: H1 results are reported per cohort without adjustment; H2 is the single confirmatory claim of the
  extension.

## 8. Sequence

T08: cohort lock + splits + float32 QC + calibration scoring (SPH, Georgia). T08-M: MIMIC waveform download of
selected subjects (separate Tuan approval; size estimate ~18 GB) and the same steps. T09: per-cohort freeze + one-time
test opening + analysis + H2 pooling.
