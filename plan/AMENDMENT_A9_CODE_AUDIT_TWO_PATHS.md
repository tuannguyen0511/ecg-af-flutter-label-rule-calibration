# AMENDMENT A9 · LSAS code-semantics audit: two independent paths · NCHU_5090_A03

Status: **APPROVED by Tuan 2026-11-30** (proposed by Director the same day). It does not touch the primary or
secondary calibration results. It concerns only the dataset-audit contribution (code 164890007 by batch).
No test split is used.

## Common rule

Path A (clinician) and Path B (model-free signal analysis) are specified before either produces a result. They are
run blind to each other. Both are reported whatever they show. Neither path replaces labels in any calibration analysis.

## Path A · Clinician re-read (reference standard if obtained)

- Sample, categories and blinding as A7 §6 and T10C (200 records).
- **Nested priority subset (fixed now):** the first 15 records of each of the 5 groups in the locked random reading
  order (75 records). If the reader can only do the subset, it is the analysis set. If the reader does all 200, all 200
  are analysed. The reader does not know which records are in the subset.
- Analysis: proportion read AF / AFL / other / uncertain per group, with Wilson 95 % CI. Second reader optional
  (Cohen's κ).

### A9.1 · Reader convenience (requested by Tuan 2026-11-30, before any ECG was read)

- File names get a sequence number in front of the blind code (`001_CODE.png`). Images are not changed.
- Set 1 = the 75-record nested subset, numbers 001–075, in locked reading order. Set 2 = the other 125, numbers
  076–200, in locked reading order. The two sets are packaged separately.
- Replaces "the reader does not know which records are in the subset": the reader knows Set 1 is to be read first,
  but is not told how it was chosen, nor anything about groups.
- Membership of each set is fixed. No record is added, removed or swapped by anyone.
- Answers are entered in a tick-box form with the same four categories and confidence 1–3.

### A9.2 · Agreement between Path A and Path B (APPROVED by Tuan 2026-12-01)

Timing: written after the Director had seen the frozen Path B results (T13) and **before any clinician answer was
received**. Path B is not changed by anything below (rule, threshold and outputs stay as frozen: T13 manifest
33054570…6967e).

- **Reader file:** the returned results file (or the transcribed paper sheet, checked once against the sheet) is
  hashed on receipt, before it is joined to any key. Answers are not edited. The join is done only after that.
- **Analysis set:** Set 1 (75). If all 200 are completed, all 200, as in A9. If Set 1 is incomplete, the answered
  Set 1 records, with the number stated. A partly completed Set 2 is only a secondary analysis, pooled with Set 1.
- **Reference:** the clinician's reading. With two readers, the primary reader is the first to return a complete
  Set 1; between-reader agreement is reported as Cohen's κ on the four categories.
- **Primary agreement:** records read **AF or AFL** that have a valid Path B result. Report the 2×2 table, percent
  agreement, Cohen's κ, Path B sensitivity for AFL and specificity (AF) with Wilson 95 % CIs, and the AUROC of the
  frozen Path B probability for AFL vs AF with a record-level bootstrap 95 % CI (2,000 draws, seed 20261201).
  If either reading class has fewer than 10 records, report the counts only (no κ, AUROC or rates).
- **OTHER and UNCERTAIN:** not part of the agreement figures; report their counts and their Path B classes.
  Path B failures are counted separately.
- **One sensitivity analysis:** the primary agreement restricted to reader confidence 2 or 3.
- **By group:** counts only, descriptive. The sample is enriched by design, so no figure here estimates a prevalence
  in LSAS and no weighting is applied.
- **Reporting:** results are reported whatever they show. If the paths disagree, the clinician reading governs the
  clinical wording and the disagreement is stated.

## Path B · Model-free atrial-activity analysis (triangulation, exploratory; run whether or not Path A happens)

- Features computed from the signal only, with no training on any diagnostic label:
  (1) RR irregularity: RMSSD/mean RR and RR coefficient of variation (QRS from lead II, fallback V5);
  (2) atrial spectrum after average-beat QRST subtraction in leads V1 and II: dominant frequency in 3–12 Hz and
  spectral concentration (power within ±0.5 Hz of the peak divided by power in 3–12 Hz).
- **Development and validity gate on PTB-XL folds 1–9 only** (AFIB-only vs AFLT-only): fix one rule (logistic
  regression on these features, or a pre-listed threshold rule). **Gate: cross-validated AUROC AF vs AFL ≥ 0.80.**
  The number of AFLT records is small, so report the CI. If the gate fails, Path B is reported as failed and is not
  applied to LSAS.
- External check before use: LSAS calibration, batches 01–10, AF_only vs AFL_only (report AUROC; no refitting).
- Application: LSAS calibration and audit records, groups AF (01–10), 164890007 in 01–10, 13–18 and 19–21,
  and neither. Report distributions, the proportion classified AF-like, and bootstrap CIs.
- If Path A exists: report agreement of Path B with the clinician as a validation of Path B.
- Limits, to be stated: flutter with variable conduction is irregular; 10-s recordings limit spectral resolution;
  Path B is **not** a diagnosis and does not upgrade the claim to OBSERVED. Only Path A can do that.

## Excluded as a comparator, with reasons

- **General chatbots / vision LLMs reading ECG images:** no validated flutter performance found, outputs change with
  model version, and the reading is not reproducible.
- **Open ECG foundation models pretrained or fine-tuned on PhysioNet/CinC 2021** (for example ECG-FM, which lists
  PhysioNet 2021 among its training data): PhysioNet 2021 contains Chapman-Shaoxing and Ningbo, the sources of LSAS,
  so agreement would be circular. Any other external model is admissible only if its documented training data exclude
  Chapman-Shaoxing, Ningbo and LSAS **and** it has a separate flutter output with published performance. None verified
  so far (UNKNOWN).
- **Commercial ECG-cart interpretation software:** admissible only if a collaborating hospital can run it on these
  signals; access and input format are unverified. If obtained, report it as a second machine reference.

## Claim wording by outcome

| Evidence available | Wording in the paper |
|---|---|
| Path A supports AF reading | observed on blinded re-read of a sample |
| Path A does not support it | hypothesis not supported; report as is |
| Path B only | model-score and signal-feature evidence consistent / not consistent; not clinically verified |
| Neither | batch-dependent code use observed; clinical meaning unknown |
