"""Helpers shared with run_drive_light.py (segments of update drives; labelled-budget DB)."""
import numpy as np
from fpsim import vienna as V
from fpsim import update as U
RES_M, SEG_KM = 20.0, 0.5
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


