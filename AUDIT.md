# fpsim audit report, version 3 (response to the second independent audit, 11 Dec 2026)

The second audit (`FPSIM_v4_independent_audit.pdf`) re-rated the 24 original findings (7 fixed,
13 partly fixed, 3 not fixed, 1 fix that introduced a new problem) and added 12 implementation
findings (V01 to V12) and 13 manuscript findings (P01 to P13). v5 answers them below. All v4
numbers are superseded by v5; v3/v4 result files remain for history only.

## v5 checks

| Check | Result |
| --- | --- |
| Sanity tests | 21 of 21 pass (v5 adds tie-break, 2-parameter, no-fix and golden-result tests) |
| Keyed claim checker (`audit/check_claims_v5.py`) | 212 of 212 checks pass; every claim keyed to explicit seed sets, methods and split identifiers; missing or duplicate runs fail |
| kNN ties | broken deterministically (distance rounded to 1e-6 dB^2, then grid index); exact ties no longer depend on the BLAS build; distances within rounding of a 1e-6 boundary still can. Environment recorded in `ENVIRONMENT.txt` and `requirements-lock.txt` |
| Gate | one threshold (0.936) frozen by `scripts/calibrate_gate.py` on development cities 10 to 14 from the deployed candidate only; the runner, analysis and checker read `results/v5/gate.json` |

## Response to the second audit

| ID | v5 status | What changed / evidence |
| --- | --- | --- |
| F03 | Fixed | Single frozen gate (0.936). It accepts 12/12 confirmatory cities in E1 and E4, so gated = unconditional; stated in the paper |
| F04 / V01 | Fixed (design) | Regions chosen from historical positions only (`scripts/select_regions_v5.py`), 4 per operator; all 10 attempted regions reported, 5 contribute |
| F05 / V09 | Fixed | Track decoder keeps no-evidence reports as no-fix and skips unanchored tracks; `nearest` maps NaN to -1, never row 0 (unit test) |
| F06 | Fixed for E1-real; partly for E2 | Rolling origin: update days strictly before each test day. E2 keeps one post-change day but drops test snapshots within 30 s of an update snapshot |
| F07 | Open, disclosed | Retrospective masking with campaign-derived geometry; labelled reference split into augmented and fixed-grid versions |
| F09 / V05 | Fixed | E2 crop is a pre-registered region; vocabulary from pre-cut days plus the new eNB's cell IDs; site estimator ranks only locatable reports (estimate in 4/5 splits) |
| F10 | Fixed | Availability, 100 m and 250 m success (no fix = fail), common-support p50/p95, per split for E2 |
| F11 | Open, disclosed | Border-height reuse for out-of-region rays and fixed 2 s scanner aggregation unchanged |
| F12 | Fixed | Auditor's crossed design rerun on v5 and reported in full (both cohorts, both areas) |
| F13 | Partly fixed | Real labelled reference reported as augmented (adds roads) and fixed-grid; NN reference still the scoped re-survey, labelled as such |
| F14 | Reframed | E5 stated as oracle-assisted sensitivity |
| F16 | Fixed | Equal-budget NN control in simulation and, new in v5, on real data |
| F17 | Open | U-Net vs GP remains an information-budget comparison |
| F18 | Fixed | NN recovery labelled with its scoped reference; NN rows carry no kNN recovery |
| F19 | Fixed | Mixed indoor cohort reported on common fixes with availability |
| F20 | Fixed | Standard (0.50 dB) and leave-one-cell-out (1.50 dB) detectors side by side: azimuth 10/10 right cell (5/10 full fault) for both; tilt 6/10 vs 3/10; controls 0/10 for both |
| F22 | Fixed | Primary real test = exact sign-flip over regions; site Wilcoxon secondary |
| F23 / V11 | Fixed | Keyed checker; availabilities at 2 decimals; real drift claims dropped from the paper |
| F24 | Partly fixed | Permutation test retained; unlabelled-method interface still carries hidden coordinates in a private field |
| V02 / V04 | Fixed | BKM and UMa priors each get their own update area; direct prior-vs-prior contrast reported (p = 0.19 site, 0.50 region) |
| V03 | Fixed | 2-parameter fitter rebuilt (within-cell centring, median-centred outlier rejection); recovers -6/+6 dB offsets exactly (unit test). Still no gain |
| V06 | Fixed | Real NN rerun on the v5 cohort with an equal-budget control: 265 m vs 160 m for kNN |
| V07 | Reframed | Real drift-monitor result withdrawn from the paper's claims (dataset cannot validate it) |
| V08 | Fixed | Duplicate cells dropped; E2 arrays identical across versions |
| V10 | Fixed | Near-DB mask via KD-tree; affected-near stratum reported |
| V12 | Fixed | Deterministic tie-break; golden test regenerated against `results/v5_dev.json` |
| P01 to P13 | Fixed in the doc | Design section rewritten to match the code ("What was built" table; Sionna, generative models, PRU gate marked as proposed); abstract and claims reworded per the audit |

## Additions after v5 (11 Dec 2026, afternoon)

| Item | Result | Files |
| --- | --- | --- |
| E4 equivalence | TOST with a 1 m margin (declared before running): 90 % CI -0.46 to +0.34 m, p = 0.0007; exact sign-flip p = 0.001 | `scripts/equivalence_e4.py`, `results/v5/equivalence_e4.json` |
| Drive-test-light (real) | Twin-chosen vs random labelled road segments, 0.5 to 8 km, 22 splits: gradual non-significant gain (all update drives +14.6 m over the twin, p = 0.43); twin-chosen roads no better than random | `scripts/run_drive_light.py`, `analysis_drive_light.py`, `results/v5/drive_light*.csv` |
| Correction | The augmented labelled reference restores the hidden eNB's historical measurements (audit F07); it is now labelled an oracle upper bound in the paper | doc |
| DoNext | Checked as a replacement dataset: dates and times are removed from mobile measurements and neighbour cells are smartphone PCIs, so it cannot order changes in time | - |
| Checker | 212 of 212 checks pass | `audit/check_claims_v5.py` |

## New diagnostic (v5)

The learning step was tested at its fairest on real data: placement by old-database kNN, HMM on
timestamp tracks, 10 % GNSS labels and all-GNSS labels, crossed with 20 vs 5 reports per cell.
None beats the twin alone. `scripts/diag_route_overlap.py` shows why: a median of 10.6 % of
affected-area test reports lie within 60 m of an update report that hears the new cell.


---

# Previous report (version 2)


Version 1 of this report (`audit/superseded/AUDIT_v1.md`) claimed 13/13 tests and 66/66 claims. The
independent audit found that the 66/66 checker admitted a failing inequality (F23), that four code
defects changed results (F01, F05, F15, part of F03) and that several comparisons were missing or
unfair. Every v1/v2 number is superseded. All quoted numbers now come from the v3 runs below.

## 1. Re-run

```
pip install numpy scipy pandas matplotlib pyarrow scikit-learn tifffile zarr pyproj torch pytest
export PYTHONPATH=.
python -m pytest -q audit/test_sanity.py      # 18 tests
python audit/check_claims_v4.py               # 135 v3 + 69 v4 claims, read-only, exit code 1 on any failure
python analysis_v3.py                         # tables -> results/v3/*.csv, summary_v3.json
python make_figures_v3.py                     # figures/v3/*.png (300 DPI, one per file)
```

Job definitions (exact commands, seeds and config overrides) are in section 4.

## 2. Check results (v3)

| Check | Result |
| --- | --- |
| Sanity tests | 18 of 18 pass (v4 adds the label-permutation test) |
| Quoted claims recomputed from raw JSON/NPZ at full precision | v3: 135 of 135; v4: 69 of 69 (`audit/check_claims_v4.py` runs both) |
| Exact re-run of a stored experiment (E4 seed 10, v3 dev config) | identical to 1e-6 m |
| Confirmatory cohort | cities 500-511, never used during development (F16) |
| Seed sets | dev 10-14, U-Net train 100-119 / val 120-123, drift calibration 300-329, drift test 400-409, confirmatory 500-511 |
| Real-data split (E1) | by drive date: 9 historical days build region, vocabulary, candidate list and DB; 8 later days split by date into unlabelled and test |

## 3. Response to each finding

Status: **Fixed** (code or protocol changed and rerun), **Reframed** (result kept, claim narrowed),
**Open** (disclosed as a limitation; not fixed).

| ID | Sev. | Finding (short) | Status | What changed / v3 evidence |
| --- | --- | --- | --- | --- |
| 01 | High | Vienna azimuths used as CCW-from-east | Fixed | `source_bearing_to_grid` (geodesic 100 m step, EPSG:31287); cardinal-point unit test. After the fix the BKM twin has no all-roads advantage: -0.3 m vs stale, p = 1.0 |
| 02 | High | Raw CM delta beats the E4 framework | Reframed | `cm_delta` baseline in every table. v3: raw CM delta 17.0 m vs twin 18.1 m, 12/12 cities. E4 is reported as a known-configuration update; no twin/MDT/AI claim for E4 |
| 03 | High | Headline assumes every update is installed | Fixed | Gate threshold 0.85 from dev seeds 10-14; deployed policy = install if accepted, else keep stale. E1: unconditional 29.1 m (28 % recovery vs full re-survey), gated 30.0 m (23 %), 11/12 accepted. NN lifecycle under the gated policy not recomputed (open) |
| 04 | High | Twin chooses its own test footprint; selection uses withheld data | Fixed (mostly) | Region, ≥50-detection vocabulary and eNB candidates use historical days only. Affected area = 600 m around the CM site position (independent of the twin). Results reported on all roads, affected area and within 40 m of a DB pixel. Site-strength strata not added |
| 05 | High | Unlocatable report gets an arbitrary coordinate | Fixed | kNN and NN return no-fix (NaN) when no usable cell is known; availability and common-support metrics reported |
| 06 | High | 120-s bins leak temporal proximity | Partly fixed | E1-real split by drive date. E2 has one post-change day, so it keeps 2-min blocks (disclosed) |
| 07 | Med | Hidden-site geometry from campaign-derived descriptors; columns deleted retrospectively | Open | E1-real still simulates the change by hiding an observed eNB. Disclosed |
| 08 | High | New logical eNB is not a commissioned site | Fixed | Renamed "newly observed eNB" everywhere |
| 09 | High | E2 uses held-out GPS; too few observations | Fixed / negative | Unlabelled half no longer filtered by true position. Reports fitted per new cell: 0-2 (GP needs 20). Site estimate possible in 1 of 5 splits. E2 cannot test new-cell learning; reported as non-informative |
| 10 | High | p50 hides tail and availability effects | Fixed | E2 common support: stale p50 92.8 m / p95 578 m / availability 0.82; labelled same-day data 95.8 / 427 / 0.98. Label-free variants equal stale within 2.5 m |
| 11 | Med | Boundary extension and scanner aggregation alter inputs | Open | Disclosed |
| 12 | High | E4 near-oracle result relies on cancellation; fragile to multipath | Fixed (stress test, reconciled in v4) | v3 stress truth: E4 gain 7.04 → 4.13 → 3.85 m at 0/25/50 % steering-insensitive power, scored where the stressed truth changes. The auditor's script replayed on the fixed code (`audit/replay/auditor_stress.py`, cities 0-8, nominal affected area): 8.08 → 2.97 → 0.30 m, recovery 84 → 54 → 7 %. The difference is the scoring area: the v3 cohort leaves out places where the twin predicts a change that did not happen, so the replay is the fair number |
| 13 | High | "Full" re-survey restricted by the twin mask | Fixed | `resurvey_full` (whole-grid labelled survey) added; recovery reported against both references. Sparse-GP budget matching and label-count curves: open |
| 14 | High | E5 gives sensing privileged geometry | Reframed | All sites act as sensors and the historical grid is the full pre-change grid, but the detector still compares true height rasters. E5 is presented as conditional on oracle-assisted geometry, not as evidence for deployable ISAC |
| 15 | Med | Batch-dependent ray sampling; dropped calibration vector | Fixed | Fixed per-link sampling (batch-invariance test); full calibration state copied (zero-change test) |
| 16 | High | Evaluation city visible during NN development | Fixed (v4) | Confirmatory cohort 500-511. v4 adds an equal-budget control (same fine-tuning on the unchanged old DB): it gains 3.8 m over the stale NN (E1); the regenerated-DB NN beats the control by 7.0 m (E1) and 4.0 m (E4), 12/12 each. Recovery against the control: 78 % (E1), 89 % (E4) |
| 17 | Med | U-Net vs GP compares information budgets | Open | Reported as an information-budget comparison (U-Net sees dense simulated truth during pretraining). E1: U-Net 1.2 m better than GP, p = 0.02 |
| 18 | Med | NN recovery normalised by kNN endpoints | Fixed | Within-backend recovery: E1 85 %, E4 93 % |
| 19 | Med | Test users outdoor, no device offsets | Fixed (v4) | `test_mix="mixed"`: 40 % indoor users (entry loss N(15, 5) dB) and device offsets N(0, 3) dB for all. Errors roughly triple (E1 stale 101.4 m); twin + MDT still gains 12.3 m (p = 0.012, 26 % recovery); raw CM delta still best for E4 |
| 20 | Med | Drift claims need narrower wording | Fixed (v4) | Intervals, correct-cell vs full-delta counts, report budget stated. v4 leave-one-cell-out statistic (threshold 1.5 dB from cities 300-329): azimuth 10/10, tilt 3/10 (was 6/10), controls 0/10 |
| 21 | Med | False-alarm cost conditional on forced update | Fixed | False-alarm cost claim removed. v3 controls: 0/10 alarms (95 % CI 0-0.31) |
| 22 | Med | Statistical unit and recovery denominator | Fixed | City / site is the unit; exact paired Wilcoxon; recovery = ratio of aggregate gains, suppressed when the gap < 2 m |
| 23 | High | Checker passed a failing inequality | Fixed | `audit/check_claims_v3.py`: full precision, read-only, nonzero exit on failure. Old checker and figure code (which wrote NPZ files) moved to `audit/superseded/` |
| 24 | Med | Text search cannot certify label separation | Partly fixed (v4) | Test `test_label_free_methods_ignore_hidden_positions`: shuffling the hidden positions of unlabelled and hold-out reports leaves every method's result identical. Gate still trained on dev rows that include oracle methods (disclosed) |

Status count after v4: 12 fixed, 7 partly fixed, 2 reframed, 3 open (07, 11, 17).

## 3b. v4 additions (after the audit response)

| Item | Result | Files |
| --- | --- | --- |
| Real E1 over 9 regions, 3 operators | 21 hidden eNBs scored in the affected area (20 operator A, 1 operator C; B had no affected-area test data). Twin vs stale: 22.8 m mean, 12.2 m median, 15/21, p = 0.010; availability 0.8 → 1.0 (21/21). All roads: 1.4 m, p = 0.52. BKM building model vs UMa: p = 0.29. Regions chosen from snapshot positions and dates only (`scripts/select_regions_v4.py`) | `results/v4/E1real4*`, `real_E1_v4_summary.csv` |
| Duplicate cells in operators B and C cell info | 13 (B) and 5 (C) cells listed twice (differ only in PCI); the merge duplicated rows and could shift column geometry. Fixed with `drop_duplicates`; E2 (operator C) rerun gives identical numbers | `fpsim/vienna.py`, `results/v4/E2_real_v4.json` |
| 2-parameter new-cell correction with pooled prior | No gain: E1 30.6 m vs GP 29.1 m (p = 0.52); mixed test users 8.3 m worse than GP (p = 0.016); real data no different from twin alone (p = 0.33) | `update.param_correction` |
| Real-data drift monitor | Not testable on this dataset: drive routes differ between days, leaving 47 monitorable cell-windows, 19 with labelled shifts and 4 labelled events; AUC 0.48; 0 alarms at the prespecified threshold | `scripts/run_drift_real.py`, `results/v4/drift_real_v4*.json` |
| Equal-budget NN control, mixed test users, LOO drift, auditor stress replay, label permutation | See findings 16, 19, 20, 12, 24 above | `results/v4_*.json`, `results/v4/*.csv` |

## 4. v3 jobs

```
FPSIM_CFG='{"eval_area": "true"}' FPSIM_TAG=_v3dev python run_experiments.py main --exps E1 E4 --seeds 10 11 12 13 14 --out v3_dev.json
FPSIM_CFG='{"eval_area": "true", "nn": true, "unet_path": "results/unet_pretrained.pt"}' FPSIM_TAG=_v3 python run_experiments.py main --exps E1 E4 --seeds 500 ... 511 --out v3_main.json
FPSIM_TAG=_v3 python run_experiments.py main --exps E5 --seeds 500 ... 511 --out v3_e5.json
FPSIM_N_UNLAB=10000 FPSIM_TAG=_v3cal python run_experiments.py main --exps E6ctrl --seeds 300 ... 329 --out v3_e6_cal.json
FPSIM_N_UNLAB=10000 FPSIM_TAG=_v3test python run_experiments.py main --exps E6az E6tilt E6ctrl --seeds 400 ... 409 --out v3_e6_test.json
FPSIM_CFG='{"eval_area": "true", "truth_steer_insensitive": 0.25}' ... --exps E1 E4 --seeds 500 ... 508 --out v3_stress_sf25.json   (also 0.5 -> sf50, "truth_pl_family": "cost231" -> c231)
python scripts/run_e1_real_v3.py     # results/v3/E1_real_v3.json, E1real3_*.npz
python scripts/run_e2_real_v3.py     # results/v3/E2_real_v3.json, E2real3_*.npz
# v4
FPSIM_CFG='{"eval_area": "true", "nn": true, "unet_path": "results/unet_pretrained.pt"}' FPSIM_TAG=_v4 python run_experiments.py main --exps E1 E4 --seeds 500 ... 511 --out v4_main.json
FPSIM_CFG='{"eval_area": "true", "test_mix": "mixed"}' FPSIM_TAG=_v4mix python run_experiments.py main --exps E1 E4 --seeds 500 ... 511 --out v4_mixed.json
FPSIM_CFG='{"drift_loo": true}' FPSIM_N_UNLAB=10000 ... --exps E6ctrl --seeds 300 ... 329 --out v4_e6loo_cal.json; test seeds 400-409 -> v4_e6loo_test_merged.json
python audit/replay/auditor_stress.py E4 > results/v4/auditor_stress_E4.jsonl
python scripts/select_regions_v4.py <root> && python scripts/run_e1_real_v4.py <root> && python scripts/run_e2_real_v4.py
python scripts/run_drift_real.py <root> [month]
python analysis_v4.py
```

## 5. What the evidence supports after the audit

1. With a known configuration change, the historical fingerprint plus a model-based delta restores most of the loss (simulated E4: 86 % of the gap to a full re-survey). A raw CM delta does this slightly better than the calibrated twin. Robustness to steering-insensitive multipath is limited.
2. For a new site (simulated E1) the twin delta plus unlabelled MDT recovers 28 % of the gap (23 % under the deployed gate). The MDT step adds nothing over the twin alone (p = 0.57); U-Net correction adds 1.2 m over GP.
3. On real Vienna data the benefit appears only near the changed site: over 21 hidden eNBs the twin lowers the common-support median by 22.8 m (15/21, p = 0.010) and raises availability from 0.8 to 1.0. There is no all-roads benefit, and the building model adds nothing over UMa.
4. The neural positioning model works in simulation (fine-tuned NN beats kNN on the same regenerated DB, 11/12) but fails on real data (about 270 m median on all roads).
5. Drift detection of unreported azimuth faults is the strongest simulated component: 10/10 detected and localised to the right cell, 0/10 false alarms, also with the tested cell left out. The real dataset cannot test it.
6. ISAC-triggered updating (E5) is not tested under deployable sensing.
