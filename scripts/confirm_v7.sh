#!/bin/bash
# v7 confirmation on FRESH simulated test cities 600-611 (never used before), kappa0 = 0.5 frozen from
# results/v7/kappa_mixed.json before this run. E1 (new site), 3000 unlabelled reports, outdoor and mixed test users.
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD
K=$(python3 -c "import json;print(json.load(open('results/v7/kappa_mixed.json'))['kappa0'])")
C="{\"eval_area\": \"true\", \"gate_ratio\": 0.936, \"unet_path\": \"results/unet_pretrained.pt\", \"cafu_kappa0\": $K"
S="600 601 602 603 604 605 606 607 608 609 610 611"
FPSIM_CFG="$C}" FPSIM_TAG=_v7conf python3 run_experiments.py main --exps E1 --seeds $S --out v7_confirm_out.json > /tmp/conf_out.log 2>&1 &
FPSIM_CFG="$C, \"test_mix\": \"mixed\"}" FPSIM_TAG=_v7confmix python3 run_experiments.py main --exps E1 --seeds $S --out v7_confirm_mixed.json > /tmp/conf_mix.log 2>&1 &
wait
