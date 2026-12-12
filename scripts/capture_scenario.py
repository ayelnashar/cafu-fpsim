"""Capture one simulated E1 instance (city 500) for the scenario figure: buildings, sites, new site,
affected area, service area of the new cells, confidently placed unlabelled reports hearing a new
cell, and coverage kappa, at 300 and 3000 unlabelled reports. SIMULATED data only."""
import os, sys, pickle
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fpsim import update as U
from fpsim import scenarios as S

cap = {}
orig = U.policy
def hook(ctx, cm_db, learned_db, diag, kappa0, **cov):
    if "ctx" not in cap and diag is not None:
        base = U._twin_base(ctx)
        rows = np.where(ctx.affected)[0]
        hear = diag["conf0"] & np.isfinite(ctx.unlab.rsrp[:, ctx.new_cells]).any(1)
        cap.update(ctx=True, pts=ctx.db_old.pts, affected=ctx.affected.copy(), rows=rows,
                   service={c: rows[base[c] >= -110.0] for c in ctx.new_cells},
                   pseudo=diag["pseudo0"][hear], new=list(ctx.new_cells))
    db, info = orig(ctx, cm_db, learned_db, diag, kappa0, **cov)
    cap["kappa"] = info["kappa"]
    return db, info
U.policy = hook
out = {}
for n in (300, 3000):
    cap.clear()
    cfg = S.Config(seed=500, n_unlab=n, eval_area="true", gate_ratio=0.936, cafu_kappas=(1.01,))
    res, errs, meta = S.e1_site_addition(cfg)
    rng, scene, net, grid, model = S._common(cfg)
    cap["heights"] = scene.heights; cap["res"] = scene.res_m
    cap["sites"] = np.array([[c.x, c.y, c.site_id] for c in net.cells])
    cap["new_site"] = meta["site"]
    out[n] = dict(cap)
    print(n, cap["kappa"], flush=True)
pickle.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "v6", "scenario_500.pkl"), "wb"))
