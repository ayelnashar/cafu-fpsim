"""Run the SIMULATED experiments on the synthetic city and save raw results.

  python run_experiments.py main      --seeds 0 1 2 3 4     # E1, E4, E5
  python run_experiments.py ablation                         # A1 unlabelled volume, A2 geometry
Outputs go to results/ (JSON summaries + NPZ error arrays).  Nothing here is real data.
"""
import argparse
import json
import os
import time

import numpy as np

from fpsim.scenarios import (Config, e1_site_addition, e4_reconfiguration, e5_building_isac,
                             e6_unreported_fault)

OUT = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(OUT, exist_ok=True)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def run_main(seeds, exps=("E1", "E4", "E5"), out="main.json"):
    rows = []
    fns = {"E1": e1_site_addition, "E4": e4_reconfiguration, "E5": e5_building_isac,
           "E6az": lambda c: e6_unreported_fault(c, fault=("az", 40.0)),
           "E6tilt": lambda c: e6_unreported_fault(c, fault=("tilt", 5.0)),
           "E6ctrl": lambda c: e6_unreported_fault(c, control=True)}
    if os.environ.get("FPSIM_CFG"):              # extra Config fields as JSON, e.g. {"nn": true}
        extra = json.loads(os.environ["FPSIM_CFG"])
        fns = {k: (lambda f: (lambda c: f(Config(**{**c.__dict__, **extra}))))(v)
               for k, v in fns.items()}
    if os.environ.get("FPSIM_N_UNLAB"):          # monitoring-window study for E6
        n = int(os.environ["FPSIM_N_UNLAB"])
        fns = {k: (lambda f: (lambda c: f(Config(**{**c.__dict__, "n_unlab": n}))))(v)
               for k, v in fns.items()}
    for name, fn in [(e, fns[e]) for e in exps]:
        for s in seeds:
            t = time.time()
            res, errs, meta = fn(Config(seed=s))
            if errs:
                np.savez_compressed(os.path.join(OUT, f"{name}{os.environ.get('FPSIM_TAG', '')}_seed{s}_errors.npz"),
                                    **{k: v for k, v in errs.items()})
            rows.append({"exp": name, "seed": s, "time_s": round(time.time() - t, 1),
                         "results": res, "meta": meta})
            print(name, s, "done", rows[-1]["time_s"], flush=True)
            with open(os.path.join(OUT, out), "w") as f:
                json.dump(_clean(rows), f, indent=1)


def run_ablation(seeds):
    rows = []
    # A3: idealised MDT (outdoor points only) vs the realistic default (E1)
    for s in seeds:
        res, _, meta = e1_site_addition(Config(seed=s, indoor_frac=0.0, track_frac=0.0,
                                               device_sigma_db=0.0))
        rows.append({"ablation": "A3_ideal_mdt", "value": "ideal", "seed": s, "results": res})
        print("A3", s, flush=True)
    # A1: unlabelled sample volume (E1, proposed method)
    for n in [500, 1000, 3000, 10000]:
        for s in seeds:
            res, _, meta = e1_site_addition(Config(seed=s, n_unlab=n))
            rows.append({"ablation": "A1_n_unlab", "value": n, "seed": s, "results": res})
            print("A1", n, s, flush=True)
    # A2: CM site-position error and geometry calibration (E4, twin delta-update)
    for sig in [20.0, 40.0]:
        for ref in [False, True]:
            for s in seeds:
                res, _, meta = e4_reconfiguration(Config(seed=s, cm_pos_sigma_m=sig, refine_sites=ref))
                rows.append({"ablation": "A2_geometry", "value": {"pos_sigma_m": sig, "refine": ref},
                             "seed": s, "results": res, "cal_rmse_db": meta["calibration"]["rmse_db"]})
                print("A2", sig, ref, s, flush=True)
            with open(os.path.join(OUT, "ablation.json"), "w") as f:
                json.dump(_clean(rows), f, indent=1)
    with open(os.path.join(OUT, "ablation.json"), "w") as f:
        json.dump(_clean(rows), f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["main", "ablation"])
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--exps", nargs="+", default=["E1", "E4", "E5"])
    ap.add_argument("--out", default="main.json")
    a = ap.parse_args()
    if a.what == "main":
        run_main(a.seeds or [0, 1, 2, 3, 4], a.exps, a.out)
    else:
        run_ablation(a.seeds or [0, 1, 2])
