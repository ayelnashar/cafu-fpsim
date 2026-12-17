# cafu-fpsim: coverage-aware update of cellular fingerprint databases

End-to-end simulator and evaluation pipeline for the paper
*Coverage-Aware Fingerprint Database Update for Cellular Location-Based Services After Network Changes* (A. Elnashar, IEEE J-ISPIN, submitted).

The pipeline covers the simulator, the update methods, the Vienna real-data experiments, the statistics, a
claim checker, the paper figures and the Word manuscript. One script runs everything: `run_e2e.sh`.

## Data provenance

| Part | Data | Status |
| --- | --- | --- |
| E1 new site, E4 reconfiguration, E6 unreported faults, model-mismatch stress, NN matcher | Generated cities: 3GPP TR 38.901 UMa path loss, ray-marched line of sight, building loss, correlated shadowing | **Simulated** |
| Hidden-site splits, newly observed eNB, drive-light, CAFU on real data | Vienna 4G/5G Drive-Test Dataset (LTE scanner) and the City of Vienna building model | **Real**, public, CC BY 4.0 |

No operator data are used anywhere. The real dataset is **not** included in this repository; download it as
described below. Released per-split real results (`results/v5/real`, `results/v6/real`) are derived from it.

## What CAFU does

For every cell changed by a network event:

1. **Reconfigured cell** (tilt, azimuth, power change in the configuration record): add the change in antenna
   gain and power to the stored RSRP values (raw configuration delta).
2. **New cell**: predict its RSRP with a propagation model calibrated on the old database.
3. **Learning from unlabelled UE reports (MDT)** is applied to a new cell only if the reports cover at least a
   share `kappa0` of its predicted service area (MDT coverage `kappa_c`, computed without position labels).
4. Cells below the threshold produce **drive requests**, ranked by uncovered service area and historical traffic.
5. A label-free **verification gate** decides whether the candidate database is installed.

`kappa0` and the gate threshold are set on development cities 10 to 14 only (`results/v5/gate.json`).
The manuscript uses `kappa0 = 0.5`, selected with mixed indoor/outdoor test users (`results/v7/kappa_mixed.json`,
rule in `scripts/freeze_kappa_v7.py`). The earlier outdoor-only selection (`results/v6/kappa.json`, `kappa0 = 1.01`,
never learn) is kept as the "outdoor-tuned" ablation. The mixed-user re-selection was decided after the v6 test
results were seen; it was confirmed once on fresh cities 600-611 (`scripts/confirm_v7.sh`, `results/v7_confirm_*.json`).
Summary: `results/v7/summary_v7.json` (`analysis_v7.py`).

## Install

Python 3.13 with the packages in `requirements-lock.txt` (CPU only is enough):

```bash
pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

The manuscript build also needs Node.js; `run_e2e.sh paper` installs the `docx` npm package in `paper/`.

## Run

```bash
./run_e2e.sh quick                      # smoke test, about 5 min: 2 cities, unit tests, claim checks, figures, manuscript
./run_e2e.sh audit                      # unit tests + recompute every quoted number from the released results
./run_e2e.sh paper                      # figures -> paper/figs, manuscript -> paper/manuscript.docx
VIENNA_ROOT=/path/to/dataset ./run_e2e.sh all     # full reproduction (many hours on 2 cores)
```

Stages (run in this order by `all`): `sim_dev`, `sim_test`, `sim_v5`, `sim_v7`, `real`, `analysis`, `audit`, `paper`.
`quick` writes `results/*_quick*` and does not overwrite released results. Set `JOBS` for parallel workers.

### Vienna dataset

Download the Vienna 4G/5G Drive-Test Dataset (Zenodo, DOI 10.5281/zenodo.18322065) and extract it. The pipeline
expects:

```
$VIENNA_ROOT/scanner/scanner_data_lte.parquet
$VIENNA_ROOT/estimated_cell_info/cell_info_final_lte.parquet
$VIENNA_ROOT/vienna_city_model/bkm_complete_31287.tif(.xz)     # decompressed automatically
```

Regions were pre-registered from historical data only (`results/v5/regions_v5.json`); the `real` stage reuses
them and never re-draws them.

## Layout

```
fpsim/                 simulator and methods
  scene.py             building raster, generated cities
  network.py           sites, cells, 3GPP sector antenna
  propagation.py       UMa / COST-231 path loss, line of sight, building loss, shadowing
  measurements.py      scanner surveys, UE reports (top 8 cells), MDT mixture (indoor, tracks, device offsets)
  fingerprint.py       grid database, weighted kNN, HMM map matching
  twin.py              propagation model with CM errors, calibration, site refinement
  update.py            update methods, coverage statistic, CAFU policy, verification gate
  ai.py                neural-network tile classifier, U-Net residual correction
  drift.py             drift monitor for unreported faults
  vienna.py            Vienna loaders, hidden-site and newly-observed-eNB protocols
  scenarios.py         experiments E1, E4, E5, E6 and the method set per run
run_experiments.py     simulation driver (env FPSIM_CFG, FPSIM_TAG, FPSIM_N_UNLAB)
scripts/               threshold freezing, real-data runners, drive-light, route overlap, U-Net pretraining
analysis_v5.py         v5 statistics (baselines, NN, ablations, drift, stress, real)
analysis_v6.py         v6 statistics (CAFU, coverage, cell-ID, drive planning)
audit/                 unit tests, claim checkers (212 v5 claims; every decimal number in the manuscript)
paper/                 manuscript source (content.py), Word builder with native equations, figure script
results/               released results: v5_*.json, v6_*.json, results/v5, results/v6, pretrained U-Net
AUDIT.md               response to the independent audits of earlier versions
```

## Main results (from `results/v6/summary_v6.json`)

| Setting | Stale | CAFU | Best other label-free | Re-survey |
| --- | --- | --- | --- | --- |
| Simulated new site (E1), outdoor | 34.6 m | 28.7 m | 27.8 m (U-Net always, n.s.) | 15.1 m |
| Simulated reconfiguration (E4) | 24.9 m | 17.0 m | 17.0 m (raw delta) | 17.0 m |
| Vienna hidden site, 17 sites | 176.6 m | 160.0 m | 159.4 m (U-Net always, n.s.) | 131.9 m (oracle) |

Negative results are part of the release: with 40% indoor users the frozen threshold misses a 6.1 m learning
gain; the Vienna region-level test is not significant (p = 0.19); coverage-gap drive planning is not better than
random roads.

## Citation

Cite the paper (in preparation) and the Vienna dataset: Wiedner et al., *The Vienna 4G/5G Drive-Test Dataset*,
arXiv:2603.02638; Zenodo DOI 10.5281/zenodo.18322065.

## Manuscript master copy

From v8 on, the master manuscript is the Word file `paper/manuscript/Elnashar_JISPIN_CAFU_v10.docx`. It holds the
author's own edits made in Word (author line, footnote, acknowledgment, biography and photo), which are not in
`paper/content.py`. Do not regenerate the manuscript with `paper/build_jispin.py` without first carrying those
edits into `paper/content.py`; edit the Word file directly instead.
