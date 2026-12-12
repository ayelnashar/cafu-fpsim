"""Drive-test-light experiment (REAL Vienna data, v5 cohort).

Question: how many kilometres of LABELLED driving recover most of the accuracy of a full
labelled re-survey after a new site, and does the twin choose better kilometres than chance?

For every E1-real v5 split (hidden eNB x test day, update days strictly before the test day):
  * Candidate routes = the update days' drives, cut into contiguous 0.5 km segments (breaks at
    gaps > 10 s or jumps > 200 m). An operator plans a drive on roads; the segments only say
    which roads exist, not what was measured on them.
  * Budget B km (0, 0.5, 1, 2, 4, 8, all): segments are chosen
      - twin-guided: greedily by the number of segment points where the calibrated twin predicts
        a material change (a hidden-eNB cell within 10 dB of the strongest old cell and above
        -118 dBm); uses no measurement from the update days;
      - random: 5 independent random orders (mean reported).
  * Database for a budget: historical labelled DB (hidden cells removed) + labelled reports of the
    chosen segments (expands the grid where they drive), new-cell columns filled elsewhere by the
    twin prediction plus a GP residual fitted on the chosen labelled reports (>= 5 per cell).
    Budget "all" = every update segment (the augmented labelled reference with twin fill).
  * Test: the test day's reports within 600 m of the hidden site (>= 50 reports), common support
    over every arm of the split; median, availability, share within 250 m (no fix = fail).
Writes results/v5/drive_light.csv (one row per split x arm).
Usage: python scripts/run_drive_light.py <dataset root> [region tags, e.g. A0 A1]
"""
import glob
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
warnings.filterwarnings("ignore")
from fpsim import vienna as V
from fpsim import update as U
from fpsim.fingerprint import errors
from fpsim.twin import DigitalTwin

root = sys.argv[1]
only = set(sys.argv[2:])
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "v5")
bkm = os.path.join(root, "vienna_city_model", "bkm_complete_31287.tif")
RES_M, SEG_KM = 20.0, 0.5
BUDGETS = [0.5, 1, 2, 4, 8]
N_RANDOM = 5
GP = {"ls": 60.0, "sig_f": 5.0, "sig_n": 6.0}


def segments(idx, pts, tsec):
    """Contiguous 0.5 km segments of the drives in idx; returns list of (index array, km)."""
    o = idx[np.argsort(tsec[idx])]
    segs, cur, L = [], [o[0]], 0.0
    for a, b in zip(o[:-1], o[1:]):
        d = float(np.hypot(*(pts[b] - pts[a])))
        if tsec[b] - tsec[a] > 10 or d > 200:
            if len(cur) > 1:
                segs.append((np.array(cur), L))
            cur, L = [b], 0.0
            continue
        cur.append(b); L += d / 1000
        if L >= SEG_KM:
            segs.append((np.array(cur), L)); cur, L = [b], 0.0
    if len(cur) > 1:
        segs.append((np.array(cur), L))
    return segs


def build_db(st, pts, i_hist, lab, new, tw, floor_rel=10.0):
    """Historical DB (hidden cells removed) + labelled `lab` reports, new cells filled by twin + GP."""
    R = st.R.copy()
    R[np.ix_(i_hist, new)] = np.nan
    db = V.grid_db(pts, R, RES_M, np.concatenate([i_hist, lab]) if len(lab) else i_hist)
    best = U.best_server(db)
    floor = np.maximum(-118.0, best - floor_rel)
    for c in new:
        pred = tw.predict(c, db.pts)
        ok = np.isfinite(R[lab, c]) if len(lab) else np.zeros(0, bool)
        if ok.sum() >= 5:
            resid = R[lab[ok], c] - tw.predict(c, pts[lab[ok]])
            pred = pred + U.gp_fit_predict(pts[lab[ok]], resid, db.pts, **GP)
        fill = ~np.isfinite(db.F[:, c]) & (pred > floor)
        db.F[fill, c] = pred[fill]
    return db


rows = []
for f in sorted(glob.glob(os.path.join(OUT, "real", "E1_real_v5_*.json"))):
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
    twins = {}
    for r in blk["rows"]:
        new = list(np.where(st.cells.enb_id.values == r["enb"])[0])
        site = st.cells.loc[new, ["x", "y"]].mean().values
        it = np.where(sday == r["test_day"])[0]
        it = it[np.hypot(*(pts[it] - site).T) <= 600]
        if len(it) < 50:
            continue
        if r["enb"] not in twins:
            R_h = st.R.copy(); R_h[:, new] = np.nan
            db_old = V.grid_db(pts, R_h, RES_M, i_hist)
            net = V.network_from_cells(st.cells)
            calib = [c.cell_id for c in net.cells if c.active and c.cell_id not in new]
            tw = DigitalTwin(scene, net, k_bldg_db=1.0)
            tw.calibrate(db_old, calib, rng=np.random.default_rng(int(r["enb"])))
            fr = st.cells.freq_khz.values
            for c in new:
                same = [tw.c[k] for k in calib if k in tw.c and fr[k] == fr[c]]
                tw.c[c] = float(np.median(same)) if same else 0.0
            twins[r["enb"]] = (tw, db_old)
        tw, db_old = twins[r["enb"]]
        iu = np.where(np.isin(sday, r["update_days"]))[0]
        segs = segments(iu, pts, tsec)
        # twin-guided score: predicted material change at the segment points (no update measurements)
        best_old = U.best_server(db_old)
        g = db_old.nearest(pts, RES_M)
        bo = np.where(g >= 0, best_old[np.maximum(g, 0)], -118.0)
        chg = np.zeros(len(pts), bool)
        for c in new:
            chg[iu] |= tw.predict(c, pts[iu]) > np.maximum(-118.0, bo[iu] - 10.0)
        score = np.array([chg[s].sum() for s, _ in segs])
        km = np.array([L for _, L in segs])
        test = V.Meas(V.top_n(st.R[it], 8), True, pts[it])
        arms = {"stale": db_old, "twin_only": build_db(st, pts, i_hist, np.array([], int), new, tw),
                "all_update_labelled": build_db(st, pts, i_hist, iu, new, tw)}
        orders = {"guided": list(np.argsort(-score, kind="stable"))}
        rng = np.random.default_rng(int(r["enb"]) * 7 + len(r["update_days"]))
        for k in range(N_RANDOM):
            orders[f"random{k}"] = list(rng.permutation(len(segs)))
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
                arms[f"{name}_{B}"] = build_db(st, pts, i_hist, lab, new, tw)
                used[f"{name}_{B}"] = tot
        E = {k: errors(db.locate(test.rsrp), test.pos) for k, db in arms.items()}
        com = np.all([np.isfinite(e) for e in E.values()], 0)
        for k, e in E.items():
            rows.append({"region": tag, "site": f"{tag}:{r['enb']}", "test_day": r["test_day"], "arm": k,
                         "km_used": used.get(k, 0.0 if k in ("stale", "twin_only") else float(km.sum())),
                         "km_available": float(km.sum()), "n_common": int(com.sum()),
                         "p50c": float(np.median(e[com])) if com.sum() >= 10 else np.nan,
                         "avail": float(np.isfinite(e).mean()),
                         "s250": float(np.mean(np.nan_to_num(e, nan=np.inf) <= 250))})
        print(tag, r["enb"], r["test_day"], "segments", len(segs), f"km {km.sum():.1f}", "common", int(com.sum()),
              {k: round(np.median(E[k][com]), 1) for k in ("stale", "twin_only", "guided_1", "random0_1", "all_update_labelled") if k in E},
              flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"drive_light{'_' + '_'.join(sorted(only)) if only else ''}.csv"), index=False)
