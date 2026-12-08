# AMENDMENT A10 · Leave-one-cohort-out pooling (sensitivity to LSAS label coding) · NCHU_5090_A03

Status: **PROPOSED by Director 2026-12-07; Tuan asked to run it ("chạy tiếp") 2026-12-07.** Post hoc, EXPLORATORY,
labelled as such in the paper. Reason: Path B (T13) showed that records coded 164890007 in LSAS batches 13–18 look AF-like
and batches 01–10 / 19–21 are mixed, so the LSAS size of E may partly reflect coding, and LSAS carries the largest E.

## Scope (no new data access)
- Uses only frozen outputs: `outputs\T12B\summary_all_models.csv` (E, CI, variance per cohort × model), `outputs\T12A`,
  `outputs\T09`, `outputs\T05`. No waveform read, no model, threshold, split or preprocessing change, no test opening.
- Method: DerSimonian–Laird random-effects pooling exactly as A6 §7 / T12B STEP 3 (same variances), plus fixed-effect,
  tau², I², Q and the Hartung–Knapp/prediction interval only if A6 §7 specifies it (else as T12B prints).

## Analyses (all labelled EXPLORATORY)
1. **M3 (primary model), cohorts LSAS, SPH, Georgia, MIMIC:** pooled E for all four (k=4); each leave-one-out (k=3), in
   particular **without LSAS** (SPH, Georgia, MIMIC).
2. **M3-CPSC**, same sets where all four cohorts exist; **M4 and M5** over LSAS, SPH, Georgia (MIMIC not available for them):
   all three (as T12B) and without LSAS (k=2; report the point estimates, the pooled value, and that k=2 gives no
   usable heterogeneity estimate).
3. Table of each cohort's E with 95 % CI and whether it excludes 0, for the full recalibration, side by side with the
   intercept-only variant (from `intercept_only_variant.csv` files already frozen).
4. Report I² and tau² with and without LSAS.

## Decision rule, fixed now
- If the pooled E without LSAS has a 95 % CI above 0: the penalty is reported as present outside LSAS, with its size.
- If it includes 0: the paper states that the pooled penalty depends on LSAS and that LSAS code semantics are unverified.
- Either result is reported. No model or definition is changed after seeing it.

## What this does not do
It does not verify the clinical meaning of code 164890007 (needs a clinician; Path A dropped) and does not upgrade
any claim to OBSERVED.
