# v5 simulation jobs as run (export PYTHONPATH=. first)
S="500 501 502 503 504 505 506 507 508 509 510 511"
FPSIM_CFG='{"eval_area": "true"}' FPSIM_TAG=_v5dev python3 run_experiments.py main --exps E1 E4 --seeds 10 11 12 13 14 --out v5_dev.json
python3 scripts/calibrate_gate.py
G=$(python3 -c "import json;print(json.load(open('results/v5/gate.json'))['gate_ratio'])")
FPSIM_CFG="{\"eval_area\": \"true\", \"gate_ratio\": $G, \"nn\": true, \"unet_path\": \"results/unet_pretrained.pt\"}" FPSIM_TAG=_v5 python3 run_experiments.py main --exps E1 E4 --seeds $S --out v5_main.json
FPSIM_CFG="{\"eval_area\": \"true\", \"gate_ratio\": $G, \"test_mix\": \"mixed\"}" FPSIM_TAG=_v5mix python3 run_experiments.py main --exps E1 E4 --seeds $S --out v5_mixed.json
FPSIM_CFG="{\"gate_ratio\": $G}" FPSIM_TAG=_v5 python3 run_experiments.py main --exps E5 --seeds $S --out v5_e5.json
G=$(python3 -c "import json;print(json.load(open('results/v5/gate.json'))['gate_ratio'])")
S9="500 501 502 503 504 505 506 507 508"
FPSIM_N_UNLAB=10000 FPSIM_TAG=_v5cal python3 run_experiments.py main --exps E6ctrl --seeds $(seq -s ' ' 300 329) --out v5_e6_cal.json
FPSIM_N_UNLAB=10000 FPSIM_TAG=_v5test python3 run_experiments.py main --exps E6az E6tilt E6ctrl --seeds $(seq -s ' ' 400 409) --out v5_e6_test.json
for SF in 25 50; do FPSIM_CFG="{\"eval_area\": \"true\", \"gate_ratio\": $G, \"truth_steer_insensitive\": 0.$SF}" FPSIM_TAG=_v5sf$SF python3 run_experiments.py main --exps E1 E4 --seeds $S9 --out v5_stress_sf$SF.json; done
FPSIM_CFG="{\"eval_area\": \"true\", \"gate_ratio\": $G, \"truth_pl_family\": \"cost231\"}" FPSIM_TAG=_v5c231 python3 run_experiments.py main --exps E1 E4 --seeds $S9 --out v5_stress_c231.json
python3 audit/replay/auditor_factorial.py 0 1 2 3 4 5 6 7 8 500 501 502 503 504 505 506 507 508 > results/v5/factorial.jsonl 2> results/v5/factorial.err
FPSIM_CFG='{"drift_loo": true}' FPSIM_N_UNLAB=10000 FPSIM_TAG=_v5loocal python3 run_experiments.py main --exps E6ctrl --seeds $(seq -s ' ' 300 329) --out v5_e6loo_cal.json
FPSIM_CFG='{"drift_loo": true}' FPSIM_N_UNLAB=10000 FPSIM_TAG=_v5lootest python3 run_experiments.py main --exps E6az E6tilt E6ctrl --seeds $(seq -s ' ' 400 409) --out v5_e6loo_test.json
