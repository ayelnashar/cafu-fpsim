#!/usr/bin/env bash
# End-to-end pipeline: simulation -> Vienna real data -> analysis -> audit -> figures -> manuscript.
#
#   ./run_e2e.sh quick                 smoke test (2 cities, ~10 min); writes results/*_quick*, keeps released results
#   ./run_e2e.sh all                   full reproduction (sim + real + analysis + audit + paper), many hours on 2 cores
#   ./run_e2e.sh <stage> [<stage> ...] run selected stages, in order:
#        sim_dev     dev cities 10-14: freeze gate threshold tau and coverage threshold kappa0
#        sim_test    test cities 500-511: E1/E4 at 3000 and 300 reports, mixed users (CAFU v6)
#        sim_v5      baselines kept from v5: NN matcher, drift monitor (E6), model-mismatch stress
#        sim_v7      kappa0 re-selected on mixed-user dev cities; confirmation on fresh cities 600-611
#        real        Vienna hidden-site splits, newly observed eNB, drive-light, route overlap, CAFU on real
#        analysis    summary JSON/CSV in results/v5 and results/v6
#        audit       unit tests + claim checkers (read-only)
#        paper       figures (paper/figs) and manuscript (paper/manuscript.docx)
#
# Environment:
#   VIENNA_ROOT  path to the extracted Vienna 4G/5G Drive-Test Dataset (needed by the 'real' stage)
#   JOBS         parallel workers for simulation (default 2)
#   JISPIN_TEMPLATE  path to the IEEE J-ISPIN Word template; the paper stage then also builds paper/manuscript_jispin.docx
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
JOBS="${JOBS:-2}"
UNET='"unet_path": "results/unet_pretrained.pt"'
S12="500 501 502 503 504 505 506 507 508 509 510 511"
S9="500 501 502 503 504 505 506 507 508"
DEV="10 11 12 13 14"
log() { printf '\n== %s ==\n' "$*"; }

gate() { python3 -c "import json;print(json.load(open('results/v5/gate.json'))['gate_ratio'])"; }
kappa() { python3 -c "import json;print(json.load(open('results/v6/kappa.json'))['kappa0'])"; }
run() {  # run <tag> <cfg-json> <out> <exps...> -- <seeds...>
  local tag=$1 cfg=$2 out=$3; shift 3; local exps=(); while [ "$1" != "--" ]; do exps+=("$1"); shift; done; shift
  FPSIM_CFG="$cfg" FPSIM_TAG="$tag" python3 run_experiments.py main --exps "${exps[@]}" --seeds "$@" --out "$out"
}

stage_sim_dev() {
  log "sim_dev: gate threshold (dev cities $DEV)"
  run _v5dev '{"eval_area": "true"}' v5_dev.json E1 E4 -- $DEV
  python3 scripts/calibrate_gate.py
  G=$(gate)
  log "sim_dev: coverage threshold sweep (unlabelled reports 100/300/1000/3000)"
  for N in 100 300 1000 3000; do
    FPSIM_N_UNLAB=$N run _v6dev$N "{\"eval_area\": \"true\", \"gate_ratio\": $G, $UNET}" v6_dev_n$N.json E1 -- $DEV &
    [ "$(jobs -r | wc -l)" -ge "$JOBS" ] && wait -n
  done; wait
  python3 scripts/freeze_kappa.py
}

stage_sim_test() {
  G=$(gate); K=$(kappa)
  C="{\"eval_area\": \"true\", \"gate_ratio\": $G, $UNET, \"cafu_kappa0\": $K"
  log "sim_test: CAFU, cities 500-511 (gate $G, kappa0 $K)"
  run _v6 "$C}" v6_main.json E1 E4 -- $S12 &
  FPSIM_N_UNLAB=300 run _v6n300 "$C}" v6_n300.json E1 -- $S12 &
  wait
  run _v6mix "$C, \"test_mix\": \"mixed\"}" v6_mixed_part1.json E1 E4 -- $S12
  rm -f results/v6_mixed_part2.json results/v6_mixed_part3.json
}

stage_sim_v5() {
  G=$(gate)
  log "sim_v5: NN matcher and model-based baselines (v5 runs)"
  run _v5 "{\"eval_area\": \"true\", \"gate_ratio\": $G, \"nn\": true, $UNET}" v5_main.json E1 E4 -- $S12
  run _v5mix "{\"eval_area\": \"true\", \"gate_ratio\": $G, \"test_mix\": \"mixed\"}" v5_mixed.json E1 E4 -- $S12
  log "sim_v5: drift monitor (calibration cities 300-329, test 400-409)"
  FPSIM_N_UNLAB=10000 run _v5cal '{}' v5_e6_cal.json E6ctrl -- $(seq -s ' ' 300 329)
  FPSIM_N_UNLAB=10000 run _v5test '{}' v5_e6_test.json E6az E6tilt E6ctrl -- $(seq -s ' ' 400 409)
  FPSIM_N_UNLAB=10000 run _v5loocal '{"drift_loo": true}' v5_e6loo_cal.json E6ctrl -- $(seq -s ' ' 300 329)
  FPSIM_N_UNLAB=10000 run _v5lootest '{"drift_loo": true}' v5_e6loo_test_merged.json E6az E6tilt E6ctrl -- $(seq -s ' ' 400 409)
  log "sim_v5: model-mismatch stress (cities 500-508)"
  for SF in 25 50; do run _v5sf$SF "{\"eval_area\": \"true\", \"gate_ratio\": $G, \"truth_steer_insensitive\": 0.$SF}" v5_stress_sf$SF.json E1 E4 -- $S9; done
  run _v5c231 "{\"eval_area\": \"true\", \"gate_ratio\": $G, \"truth_pl_family\": \"cost231\"}" v5_stress_c231.json E1 E4 -- $S9
}

stage_real() {
  : "${VIENNA_ROOT:?set VIENNA_ROOT to the extracted Vienna 4G/5G Drive-Test Dataset (see README)}"
  T="$VIENNA_ROOT/vienna_city_model/bkm_complete_31287.tif"
  if [ ! -f "$T" ]; then log "decompressing building model"; xz -dk "$T.xz"; fi
  [ -f results/v5/regions_v5.json ] || python3 scripts/select_regions_v5.py "$VIENNA_ROOT"   # pre-registered; not re-drawn
  log "real: hidden-site splits (v5 arms, NN, learning ablations)"
  python3 scripts/run_e1_real_v5.py "$VIENNA_ROOT" ABC &
  python3 scripts/run_e1_real_v5.py "$VIENNA_ROOT" ABC rev & wait
  log "real: newly observed eNB, route overlap, drive-light"
  python3 scripts/run_e2_real_v5.py "$VIENNA_ROOT"
  python3 scripts/diag_route_overlap.py "$VIENNA_ROOT"
  python3 scripts/run_drive_light.py "$VIENNA_ROOT"
  log "real: CAFU policy, cell-ID, coverage-gap drive planning"
  python3 scripts/run_policy_real.py "$VIENNA_ROOT" &
  python3 scripts/run_policy_real.py "$VIENNA_ROOT" rev & wait
}

stage_analysis() {
  log "analysis"
  python3 analysis_v5.py > results/v5/analysis_v5.log
  python3 analysis_drive_light.py
  python3 scripts/equivalence_e4.py
  [ -f results/v6/scenario_500.pkl ] || python3 scripts/capture_scenario.py
  python3 analysis_v6.py > results/v6/analysis_v6.log
  [ -f results/v7/kappa_mixed.json ] && python3 analysis_v7.py > results/v7/analysis_v7.log || true
}

stage_sim_v7() {
  G=$(gate)
  C="{\"eval_area\": \"true\", \"gate_ratio\": $G, $UNET, \"test_mix\": \"mixed\"}"
  log "sim_v7: coverage threshold re-selected on dev cities $DEV with mixed test users"
  for N in 100 300 1000 3000; do
    FPSIM_N_UNLAB=$N run _v7mixdev$N "$C" v7_mixdev_n$N.json E1 -- $DEV &
    [ "$(jobs -r | wc -l)" -ge "$JOBS" ] && wait -n
  done; wait
  python3 scripts/freeze_kappa_v7.py
  log "sim_v7: confirmation on fresh cities 600-611 (kappa0 frozen above)"
  bash scripts/confirm_v7.sh
  python3 analysis_v7.py > results/v7/analysis_v7.log
}

stage_audit() {
  log "audit"
  python3 -m pytest -q audit/test_sanity.py
  python3 audit/check_claims_v5.py | tail -3
  python3 audit/check_numbers_v6.py
}

stage_paper() {
  log "paper"
  python3 paper/make_figures.py
  (cd paper && [ -d node_modules/docx ] || npm install --silent docx >/dev/null; python3 build.py manuscript.docx)
  if [ -n "${JISPIN_TEMPLATE:-}" ]; then python3 paper/build_jispin.py "$JISPIN_TEMPLATE" paper/manuscript_jispin.docx; fi
}

stage_quick() {
  log "quick smoke test (does not overwrite released results)"
  FPSIM_N_UNLAB=300 run _quickdev '{"eval_area": "true", "gate_ratio": 0.936, '"$UNET"'}' v6_dev_quick.json E1 -- 10
  run _quick '{"eval_area": "true", "gate_ratio": 0.936, '"$UNET"', "cafu_kappa0": 1.01}' v6_quick.json E1 E4 -- 500
  python3 - <<'EOF'
import json
for f in ("results/v6_dev_quick.json", "results/v6_quick.json"):
    for r in json.load(open(f)):
        R = r["results"]
        print(f, r["exp"], r["seed"], {k: round(R[k]["p50"], 1) for k in ("stale", "cm_delta", "twin", "cafu" if "cafu" in R else "cafu_k1.01", "resurvey_full")})
EOF
  stage_audit
  stage_paper
}

[ $# -eq 0 ] && { sed -n '2,20p' "$0"; exit 1; }
for s in "$@"; do
  case "$s" in
    all) stage_sim_dev; stage_sim_test; stage_sim_v5; stage_sim_v7; stage_real; stage_analysis; stage_audit; stage_paper ;;
    quick|sim_dev|sim_test|sim_v5|sim_v7|real|analysis|audit|paper) "stage_$s" ;;
    *) echo "unknown stage: $s"; exit 1 ;;
  esac
done
log "done"
