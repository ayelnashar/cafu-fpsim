"""v6: coverage-aware update policy (CAFU) on REAL Vienna data (hidden-eNB splits of E1-real v5).

For every split (hidden eNB x test day; update days strictly before the test day) this script
re-creates the v5 state (historical DB with the hidden cells removed, calibrated propagation model)
and evaluates:
  stale, model (= calibrated twin delta), learned (model + U-Net residual from unlabelled reports),
  cafu_k<k0> for every swept coverage threshold k0 (threshold frozen on SIMULATED dev cities only),
  cellid (position of the site of the strongest reported cell; site positions from the dataset),
  drive arms at 0.5, 1, 2, 4 km of LABELLED driving on update-day roads, chosen by
      cov  : coverage-gap score (predicted new-cell service points not covered by confidently placed
             unlabelled reports, weighted by historical traffic), computed without update positions,
      twin : predicted-change score (v5 drive-light rule),
      rand : 5 random orders (each kept),
  drive_all (all update-day drives labelled) and model_fill (model fill used by the drive arms).
Saves per-split JSON + NPZ (errors, masks) in results/v6/real in the v5 file format.
Usage: python scripts/run_policy_real.py <dataset root> [region tags e.g. A0 C1] [rev]
"""
import glob, json, os, sys, warnings
import numpy as np, pandas as pd, torch
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
warnings.filterwarnings("ignore")
from fpsim import vienna as V
from fpsim import update as U
from fpsim.fingerprint import errors, Meas
from fpsim.twin import DigitalTwin
from fpsim.ai import ResUNet

root = sys.argv[1]
args = sys.argv[2:]
rev = "rev" in args
only = {a for a in args if a != "rev"}
HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "..", "results", "v6", "real"); os.makedirs(OUT, exist_ok=True)
bkm = os.path.join(root, "vienna_city_model", "bkm_complete_31287.tif")
RES_M, SEG_KM, BUDGETS, N_RANDOM = 20.0, 0.5, [0.5, 1, 2, 4], 5
GP = {"ls": 60.0, "sig_f": 5.0, "sig_n": 6.0}
KAPPAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.01)
unet = ResUNet(); unet.load_state_dict(torch.load(os.path.join(HERE, "..", "results", "unet_pretrained.pt")))

import importlib.util
spec = importlib.util.spec_from_file_location("dl", os.path.join(HERE, "run_drive_light_lib.py"))
DL = importlib.util.module_from_spec(spec); spec.loader.exec_module(DL)

files = sorted(glob.glob(os.path.join(HERE, "..", "results", "v5", "real", "E1_real_v5_*.json")))
for f in (reversed(files) if rev else files):
    blk = json.load(open(f)); m = blk["meta"]
    tag = f"{m['operator']}{m['region_index']}"
    if not blk["rows"] or (only and tag not in only):
        continue
    x0, y0 = m["region_origin"]
    d, ci = V.load_lte_scanner(root, m["operator"])
    hist = np.array(m["hist_days"], dtype="datetime64[ns]")
    scene = V.load_bkm_scene(bkm, x0, y0, 2000.0, 5.0)
    st = V.build_matrix(d, ci, x0, y0, 2000.0, res_m=RES_M, min_det=50, vocab_days=hist)
    sday = pd.to_datetime(st.snaps.time).dt.normalize().dt.strftime("%Y-%m-%d").values
    tsec = pd.to_datetime(st.snaps.time).astype("int64").values / 1e9
    pts = st.snaps[["x", "y"]].values
    i_hist = np.where(np.isin(sday, [str(h)[:10] for h in hist]))[0]
    sites = st.cells[["x", "y"]].values.astype(float)
    cache = {}
    for r in blk["rows"]:
        jf = os.path.join(OUT, f"E1real6_{m['region_index']}{m['operator']}_{r['enb']}_{r['test_day']}.json")
        if os.path.exists(jf):
            continue
        new = list(np.where(st.cells.enb_id.values == r["enb"])[0])
        site = st.cells.loc[new, ["x", "y"]].mean().values
        if r["enb"] not in cache:
            R_h = st.R.copy(); R_h[:, new] = np.nan
            db_old = V.grid_db(pts, R_h, RES_M, i_hist)
            net = V.network_from_cells(st.cells)
            calib = [c.cell_id for c in net.cells if c.active and c.cell_id not in new]
            tw = DigitalTwin(scene, net, k_bldg_db=1.0)
            try:
                tw.calibrate(db_old, calib, rng=np.random.default_rng(int(r["enb"])))
            except (ValueError, np.linalg.LinAlgError):
                cache[r["enb"]] = None; continue
            fr = st.cells.freq_khz.values
            for c in new:
                same = [tw.c[k] for k in calib if k in tw.c and fr[k] == fr[c]]
                tw.c[c] = float(np.median(same)) if same else 0.0
            new_ok = [c for c in new if net.cells[c].active]
            aff_b = U.affected_area(tw, tw, db_old.pts, new_ok, new_ok, best_old=U.best_server(db_old))
            # historical traffic per old grid point (operator-side knowledge, labelled history)
            gh = db_old.nearest(pts[i_hist], RES_M)
            traffic = np.bincount(gh[gh >= 0], minlength=len(db_old.pts)).astype(float)
            cache[r["enb"]] = (tw, db_old, new_ok, aff_b, traffic)
        if cache[r["enb"]] is None:
            continue
        tw, db_old, new_ok, aff_b, traffic = cache[r["enb"]]
        i_un = np.where(np.isin(sday, r["update_days"]))[0]
        i_te = np.where(sday == r["test_day"])[0]
        unlab = Meas(V.top_n(st.R[i_un], 8), False, pts[i_un])
        test = Meas(V.top_n(st.R[i_te], 8), True, pts[i_te])
        ctx = U.UpdateContext(RES_M, db_old, tw, tw, new_ok, new_ok, aff_b, unlab)
        learned, diag = U.twin_pseudo(ctx, unet=unet, return_diag=True, **GP)
        dbs = {"stale": db_old, "model": U.twin(ctx), "learned": learned}
        info = {}
        for k0 in KAPPAS:
            dbs[f"cafu_k{k0:g}"], info = U.policy(ctx, None, learned, diag, k0)
        # ---- drive arms (labelled budget on update-day roads)
        segs = DL.segments(i_un, pts, tsec)
        best_old = U.best_server(db_old)
        g = db_old.nearest(pts, RES_M)
        bo = np.where(g >= 0, best_old[np.maximum(g, 0)], -118.0)
        chg = np.zeros(len(pts), bool)
        for c in new_ok:
            chg[i_un] |= tw.predict(c, pts[i_un]) > np.maximum(-118.0, bo[i_un] - 10.0)
        # coverage gap: change points farther than 60 m from any confidently placed report hearing a new cell
        p0, c0 = diag["pseudo0"], diag["conf0"]
        hear = c0 & np.isfinite(unlab.rsrp[:, new_ok]).any(1) & np.isfinite(p0).all(1)
        gap = np.ones(len(pts), bool)
        if hear.any():
            dd, _ = cKDTree(p0[hear]).query(pts[i_un]); gap[i_un] = dd > 60.0
        w = np.log1p(traffic[np.maximum(g, 0)]) * (g >= 0)
        s_twin = np.array([chg[s].sum() for s, _ in segs], float)
        s_cov = np.array([(chg[s] & gap[s]) @ w[s] for s, _ in segs], float)
        km = np.array([L for _, L in segs])
        orders = {"twin": list(np.argsort(-s_twin, kind="stable")), "cov": list(np.argsort(-s_cov, kind="stable"))}
        rng = np.random.default_rng(int(r["enb"]) * 7 + len(r["update_days"]))
        for k in range(N_RANDOM):
            orders[f"rand{k}"] = list(rng.permutation(len(segs)))
        dbs["model_fill"] = DL.build_db(st, pts, i_hist, np.array([], int), new_ok, tw)
        dbs["drive_all"] = DL.build_db(st, pts, i_hist, i_un, new_ok, tw)
        used = {}
        for B in BUDGETS:
            if B > km.sum():
                continue
            for name, order in orders.items():
                c, tot = [], 0.0
                for j in order:
                    if tot >= B:
                        break
                    c.append(j); tot += km[j]
                lab = np.concatenate([segs[j][0] for j in c])
                dbs[f"drive_{name}_{B:g}"] = DL.build_db(st, pts, i_hist, lab, new_ok, tw)
                used[f"drive_{name}_{B:g}"] = tot
        errs = {k: errors(db.locate(test.rsrp), test.pos) for k, db in dbs.items()}
        rr = np.where(np.isfinite(test.rsrp), test.rsrp, -np.inf)
        est = sites[rr.argmax(1)].copy(); est[~np.isfinite(rr.max(1))] = np.nan
        errs["cellid"] = errors(est, test.pos)
        dist_site = np.hypot(*(test.pos - site).T)
        masks = {"all": np.ones(len(i_te), bool), "affected": dist_site <= 600.0}
        row = {"operator": m["operator"], "enb": int(r["enb"]), "test_day": r["test_day"],
               "update_days": r["update_days"], "n_update": int(len(i_un)), "n_test": int(len(i_te)),
               "kappa": info["kappa"], "km_available": float(km.sum()), "km_used": used,
               "fit_n": diag.get("fit_n", {})}
        json.dump(row, open(jf, "w"), default=float)
        np.savez_compressed(jf[:-5] + ".npz", **{f"err_{k}": v for k, v in errs.items()},
                            **{f"mask_{k}": v for k, v in masks.items()})
        a = masks["affected"]
        print(tag, r["enb"], r["test_day"], "aff", int(a.sum()), "kappa", info["kappa"],
              {k: round(float(np.nanmedian(errs[k][a])), 1) for k in ("stale", "model", "learned", "cellid", "drive_all")},
              flush=True)
