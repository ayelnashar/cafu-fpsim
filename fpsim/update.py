"""Fingerprint update methods after a change event, plus the verification gate.

Methods (all regenerate only the `changed` columns inside the `affected` area):
  stale          - no update (lower bound)
  resurvey       - new labelled scanner survey of the affected area (upper bound, drive test)
  uma            - plain TR 38.901 UMa prediction from CM data, no geometry, no calibration
  twin           - calibrated digital twin; delta-update for reconfigured cells, absolute for new
  sparse_gp      - kriging (GP) of the changed cells from a few LABELLED samples, no twin
  twin_pseudo    - PROPOSED: twin + GP residual fitted on UNLABELLED samples whose positions are
                   pseudo-labelled by the old DB using unchanged cells, iterated
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from .fingerprint import FingerprintDB, errors, hmm_track_positions
from .measurements import FLOOR_DBM, Meas
from .propagation import rsrp_uma_statistical
from .twin import DigitalTwin


@dataclass
class UpdateContext:
    res_m: float
    db_old: FingerprintDB
    twin_before: DigitalTwin
    twin_after: DigitalTwin
    changed: list            # cell ids to regenerate
    new_cells: list          # subset of `changed` that did not exist before
    affected: np.ndarray     # bool [G] over db grid points
    unlab: Meas | None = None
    floor: float = FLOOR_DBM
    track_id: np.ndarray | None = None   # MDT track ids for unlab (-1 = isolated report)
    t_s: np.ndarray | None = None        # report times (s) for unlab


def affected_area(tb: DigitalTwin, ta: DigitalTwin, pts: np.ndarray, changed: list,
                  new_cells: list, thr_db: float = 3.0, min_level: float = -118.0,
                  best_old: np.ndarray | None = None, rel_db: float = 10.0) -> np.ndarray:
    """Grid points where the twin predicts a material change for any changed cell.

    best_old: strongest RSRP per grid point in the old DB.  When given, a change only counts
    where the changed cell is within `rel_db` of the best server (i.e. it would be among the
    reported neighbours), which keeps the area local.
    """
    aff = np.zeros(len(pts), bool)
    floor = np.full(len(pts), min_level) if best_old is None else np.maximum(min_level,
                                                                              best_old - rel_db)
    for cid in changed:
        after = ta.predict(cid, pts)
        if cid in new_cells:
            aff |= after > floor
        else:
            before = tb.predict(cid, pts)
            aff |= (np.abs(after - before) > thr_db) & (np.maximum(after, before) > floor)
    return aff


def best_server(db: FingerprintDB) -> np.ndarray:
    return np.nanmax(np.where(np.isfinite(db.F), db.F, -200.0), axis=1)


def _write(db: FingerprintDB, cid: int, rows: np.ndarray, vals: np.ndarray, floor: float):
    v = vals.copy()
    v[v < floor] = np.nan
    db.F[rows, cid] = v


def _twin_base(ctx: UpdateContext) -> dict:
    """Twin-based prior for every changed column over the affected rows."""
    rows = np.where(ctx.affected)[0]
    P = ctx.db_old.pts[rows]
    base = {}
    for cid in ctx.changed:
        after = ctx.twin_after.predict(cid, P)
        if cid in ctx.new_cells:
            base[cid] = after
        else:
            old = ctx.db_old.F[rows, cid]
            delta = after - ctx.twin_before.predict(cid, P)
            base[cid] = np.where(np.isfinite(old), old + delta, after)
    return base


def cm_delta(ctx: UpdateContext, raw_b, raw_a, rows_all: bool = True) -> FingerprintDB:
    """Simplest credible baseline (auditor F02): historical fingerprint + the commanded change
    from RAW CM data only.  For a reconfigured cell, add the change in antenna gain (raw CM
    position/azimuth/tilt before vs after) and in power to every existing old entry; no building
    model, calibration, MDT or affected-area mask.  New cells: plain TR 38.901 UMa from CM."""
    from .network import antenna_gain_db
    db = ctx.db_old.copy()
    P = db.pts
    for cid in ctx.changed:
        cb, ca = raw_b.cells[cid], raw_a.cells[cid]
        if cid in ctx.new_cells or not cb.active:
            v = rsrp_uma_statistical(ca, P)
            v[v < ctx.floor] = np.nan
            db.F[:, cid] = v
            continue
        old = ctx.db_old.F[:, cid]
        ok = np.isfinite(old)
        g_b = antenna_gain_db(cb, P[ok, 0] - cb.x, P[ok, 1] - cb.y)
        g_a = antenna_gain_db(ca, P[ok, 0] - ca.x, P[ok, 1] - ca.y)
        new = old.copy()
        new[ok] = old[ok] + (g_a - g_b) + (ca.p_re_dbm - cb.p_re_dbm)
        new[new < ctx.floor] = np.nan
        db.F[:, cid] = new
    return db


def stale(ctx: UpdateContext) -> FingerprintDB:
    return ctx.db_old.copy()


def resurvey(ctx: UpdateContext, survey_after: FingerprintDB) -> FingerprintDB:
    db = ctx.db_old.copy()
    db.F[ctx.affected] = survey_after.F[ctx.affected]
    return db


def uma(ctx: UpdateContext) -> FingerprintDB:
    db = ctx.db_old.copy()
    rows = np.where(ctx.affected)[0]
    for cid in ctx.changed:
        _write(db, cid, rows, rsrp_uma_statistical(ctx.twin_after.view.cells[cid], db.pts[rows]),
               ctx.floor)
    return db


def twin(ctx: UpdateContext) -> FingerprintDB:
    db = ctx.db_old.copy()
    rows = np.where(ctx.affected)[0]
    for cid, v in _twin_base(ctx).items():
        _write(db, cid, rows, v, ctx.floor)
    return db


def gp_fit_predict(X: np.ndarray, y: np.ndarray, Xs: np.ndarray, ls: float = 60.0,
                   sig_f: float = 5.0, sig_n: float = 5.0, max_fit: int = 1500,
                   rng=None) -> np.ndarray:
    """Zero-mean GP (squared-exponential) posterior mean after removing a robust constant."""
    rng = rng or np.random.default_rng(0)
    if len(y) > max_fit:
        k = rng.choice(len(y), max_fit, replace=False)
        X, y = X[k], y[k]
    mu = np.median(y)
    yc = y - mu
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    K = sig_f ** 2 * np.exp(-d2 / (2 * ls ** 2)) + sig_n ** 2 * np.eye(len(X))
    alpha = np.linalg.solve(K, yc)
    out = np.empty(len(Xs))
    for s in range(0, len(Xs), 4096):
        d2s = ((Xs[s:s + 4096, None, :] - X[None, :, :]) ** 2).sum(-1)
        out[s:s + 4096] = sig_f ** 2 * np.exp(-d2s / (2 * ls ** 2)) @ alpha
    return mu + out


def sparse_gp(ctx: UpdateContext, lab: Meas, **gp) -> FingerprintDB:
    """Baseline: kriging from a few LABELLED samples, no twin.
    New cells: kriging of the raw RSRP.  Reconfigured cells: kriging of the change relative to
    the old fingerprint (old + kriged difference), which keeps stored shadowing."""
    db = ctx.db_old.copy()
    rows = np.where(ctx.affected)[0]
    g_lab = ctx.db_old.nearest(lab.pos, ctx.res_m)
    for cid in ctx.changed:
        obs = lab.rsrp[:, cid]
        if cid in ctx.new_cells:
            ok = np.isfinite(obs)
            if ok.sum() < 3:
                continue
            v = gp_fit_predict(lab.pos[ok], obs[ok], db.pts[rows], **gp)
        else:
            old_lab = ctx.db_old.F[g_lab, cid]
            ok = np.isfinite(obs) & np.isfinite(old_lab)
            if ok.sum() < 3:
                continue
            diff = gp_fit_predict(lab.pos[ok], obs[ok] - old_lab[ok], db.pts[rows], **gp)
            old = ctx.db_old.F[rows, cid]
            v = np.where(np.isfinite(old), old + diff, np.nan)
        _write(db, cid, rows, v, ctx.floor)
    return db


def param_correction(data: dict, min_n: int = 5, prior_n: float = 10.0, b_lim: float = 0.6) -> dict:
    """data: cell -> (resid, prior level at the report).  Model (v5, audit V03):
        resid_ic = a_c + b * (prior_ic - mu_c),   mu_c = mean prior level of cell c's reports.
    The slope b is pooled over cells using WITHIN-CELL centred data (so differences between cells
    cannot masquerade as slope); outliers are rejected on median-centred residuals
    (|e - median| > 2.5 MAD).  Each cell offset a_c is the mean of its slope-corrected residuals,
    shrunk toward the pooled offset a0 with `prior_n` pseudo-reports.  Cells with fewer than
    `min_n` reports inherit (a0, b).  Returns cell -> (a, b, mu_c, n_used)."""
    cells = {c: (np.asarray(r, float), np.asarray(p, float)) for c, (r, p) in data.items()}
    fit = {c: v for c, v in cells.items() if len(v[0]) >= min_n}
    if not fit:
        return {}

    def robust_keep(e):
        if len(e) < 3:
            return np.ones(len(e), bool)
        m = np.median(e)
        mad = 1.4826 * np.median(np.abs(e - m)) + 1e-6
        return np.abs(e - m) <= 2.5 * mad

    # pooled slope from within-cell centred data, robust per cell
    xs, ys = [], []
    for r, p in fit.values():
        k = robust_keep(r)
        xs.append(p[k] - p[k].mean()); ys.append(r[k] - r[k].mean())
    x, y = np.concatenate(xs), np.concatenate(ys)
    b = float(np.clip((x @ y) / (x @ x), -b_lim, b_lim)) if (x @ x) > 1e-9 else 0.0
    offs, ns = {}, {}
    for c, (r, p) in fit.items():
        mu = float(p.mean())
        e = r - b * (p - mu)
        k = robust_keep(e)
        offs[c], ns[c] = float(e[k].mean()), int(k.sum())
    a0 = float(np.median(list(offs.values())))
    out = {}
    for c, (r, p) in cells.items():
        if c in offs:
            a = (ns[c] * offs[c] + prior_n * a0) / (ns[c] + prior_n)
            out[c] = (a, b, float(p.mean()), ns[c])
        else:
            mu = float(p.mean()) if len(p) else float(np.mean(np.concatenate([q for _, q in fit.values()])))
            out[c] = (a0, b, mu, 0)
    return out


def twin_pseudo(ctx: UpdateContext, iters: int = 2, min_obs: float = -118.0, unet=None,
                keep_frac: float = 0.5, correct_reconfigured: bool = False,
                use_tracks: bool = True, remove_offset: bool = True,
                return_diag: bool = False, corr: str = "gp", min_param: int = 5,
                prior_n: float = 10.0, min_fit: int = 20, gnss_pos=None, gnss_only: bool = False,
                **gp):
    """PROPOSED.  Unlabelled samples only; positions are never read from ctx.unlab.

    1. Reconfigured cells: delta-update (old fingerprint + twin delta), which keeps the real
       shadowing already stored in the DB.  No learned correction unless asked.
    2. New cells: twin prior + GP residual learned from unlabelled reports, pseudo-labelled with
       the delta-updated DB on all non-new cells:
         - reports that belong to MDT tracks: HMM map-matching (Viterbi on the DB grid);
         - isolated reports: weighted kNN, kept only if their kNN spread is in the most
           confident `keep_frac` (this also rejects most indoor reports).
    3. Each report's common offset (building entry loss, device bias) is estimated from its
       non-new cells and removed before the residual fit.
    4. Iterate: re-localise with the updated DB (now including new cells), refit.
    corr: "gp" (default, needs >= 20 reports per cell), "param" (2-parameter correction
    resid = a + b*(prior - mean prior), shrunk toward the estimate pooled over all target cells;
    needs `min_param` reports per cell, cells with fewer get the pooled estimate), or
    "param+gp" (param, then GP on what is left when a cell has >= `min_fit` reports).
    min_fit: reports a cell needs before the GP / U-Net runs (default 20).
    gnss_pos: optional [N, 2] array, NaN where a report carries no GNSS fix. Reports WITH a fix
    use it instead of the pseudo-position and count as confident (semi-supervised arm, a
    declared label budget); gnss_only=True fits from those reports alone.
    """
    assert ctx.unlab is not None
    U = ctx.unlab.rsrp
    rows = np.where(ctx.affected)[0]
    row_of = -np.ones(len(ctx.db_old.pts), int)
    row_of[rows] = np.arange(len(rows))
    base = _twin_base(ctx)
    db = twin(ctx)
    new_mask = np.zeros(U.shape[1], bool)
    new_mask[ctx.new_cells] = True
    targets = list(ctx.changed) if correct_reconfigured else list(ctx.new_cells)
    tracks = use_tracks and ctx.track_id is not None and (ctx.track_id >= 0).any()
    on_track = (ctx.track_id >= 0) if tracks else np.zeros(len(U), bool)

    def localise(cols):
        est, spread = db.locate(U, cols=cols, return_spread=True)
        if tracks:
            est = hmm_track_positions(db, U, ctx.track_id, ctx.t_s, cols=cols)
        pts_only = ~on_track
        thr = np.nanquantile(spread[pts_only], keep_frac) if pts_only.any() else np.inf
        return est, on_track | (spread <= thr)

    has_g = np.zeros(len(U), bool) if gnss_pos is None else np.isfinite(gnss_pos).all(1)

    def with_gnss(est, conf):
        if has_g.any():
            est = est.copy(); est[has_g] = gnss_pos[has_g]
            conf = (conf | has_g) if not gnss_only else has_g
        elif gnss_only:
            conf = np.zeros(len(U), bool)
        return est, conf

    pseudo, conf = with_gnss(*localise(~new_mask))
    diag = {"n_unlab": len(U), "targets": targets, "tracks": bool(tracks), "n_gnss": int(has_g.sum()),
            "pseudo0": pseudo.copy(), "conf0": conf.copy()}   # first placement (unchanged cells only)
    for it in range(iters):
        g = ctx.db_old.nearest(pseudo, ctx.res_m)
        r_idx = row_of[g]
        use = (r_idx >= 0) & conf
        diag[f"iter{it}_used"] = int(use.sum())
        if remove_offset:
            ref = db.F[g][:, ~new_mask]
            dif = U[:, ~new_mask] - ref
            with np.errstate(all="ignore"):
                off = np.nanmedian(np.where(np.isfinite(dif), dif, np.nan), axis=1)
            off = np.nan_to_num(off)
        else:
            off = np.zeros(len(U))
        fits = {}
        for cid in targets:
            obs = U[:, cid]
            ok = use & np.isfinite(obs) & (obs - off > min_obs)
            diag.setdefault("fit_n", {})[int(cid)] = int(ok.sum())   # last iteration wins
            fits[cid] = (ok, obs[ok] - off[ok] - base[cid][r_idx[ok]], base[cid][r_idx[ok]])
        theta = {}
        if corr in ("param", "param+gp"):
            theta = param_correction({c: (f[1], f[2]) for c, f in fits.items()}, min_param, prior_n)
            diag["param"] = {int(c): [round(float(v), 3) for v in t] for c, t in theta.items()}
        for cid in targets:
            ok, resid, prior_at = fits[cid]
            val = base[cid].copy()
            if cid in theta:
                a, b, mu = theta[cid][:3]
                val = base[cid] + a + b * (base[cid] - mu)
                resid = resid - (a + b * (prior_at - mu))
            if ok.sum() < min_fit or corr == "param":
                if cid in theta:
                    _write(db, cid, rows, val, ctx.floor)
                continue
            if unet is not None and cid in ctx.new_cells:
                from .ai import unet_correction
                c_ = unet_correction(unet, ctx.twin_after, cid, ctx.twin_after.scene,
                                     pseudo[ok], resid, db.pts[rows])
            else:
                c_ = gp_fit_predict(pseudo[ok], resid, db.pts[rows], **gp)
            _write(db, cid, rows, val + c_, ctx.floor)
        pseudo, conf = with_gnss(*localise(None))
    return (db, diag) if return_diag else db


def verify(db: FingerprintDB, ctx: UpdateContext, held: Meas, prus: Meas | None = None,
           thr_db: float = 6.0) -> dict:
    """Label-free acceptance test on held-out unlabelled samples (+ optional PRU anchors).

    For each held-out sample: localise with the candidate DB using only the UNCHANGED cells
    (so the position does not depend on the columns being tested), read the candidate's
    changed-cell fingerprint at that position, and compare with the observed RSRP.
    """
    keep = np.ones(held.rsrp.shape[1], bool)
    keep[ctx.changed] = False
    if keep.sum() < 3:
        keep[:] = True
    est, spread = db.locate(held.rsrp, cols=keep, return_spread=True)
    conf = spread <= np.nanquantile(spread, 0.5)          # same confidence filter as the update
    g = db.nearest(est, ctx.res_m)
    # per-report common offset from the unchanged cells (entry loss / device bias)
    with np.errstate(all="ignore"):
        dif = held.rsrp[:, keep] - db.F[g][:, keep]
        off = np.nan_to_num(np.nanmedian(np.where(np.isfinite(dif), dif, np.nan), axis=1))
    in_aff = ctx.affected[g] & conf
    res = []
    for cid in ctx.changed:
        obs = held.rsrp[in_aff, cid] - off[in_aff]
        pred = db.F[g[in_aff], cid]
        pred = np.where(np.isfinite(pred), pred, ctx.floor)
        ok = np.isfinite(obs)
        res.append(np.abs(obs[ok] - pred[ok]))
    res = np.concatenate(res) if res else np.array([np.nan])
    out = {"consistency_db": float(np.median(res)), "accept": bool(np.median(res) < thr_db),
           "n_checked": int(len(res))}
    if prus is not None:
        out["pru_err_m"] = float(np.nanmedian(errors(db.locate(prus.rsrp), prus.pos)))
    return out


def self_refresh(db_old: FingerprintDB, unlab: Meas, res_m: float, cells=None, keep_frac=0.5,
                 min_n: int = 30, support_m: float = 120.0, iters: int = 2, track_id=None,
                 t_s=None, **gp) -> FingerprintDB:
    """Label-free refresh of EXISTING fingerprints for slow, broad drift (no CM event).

    For every cell: residual = observed RSRP - offset - old fingerprint at the report's
    pseudo-position; a GP of the residual is added ONLY to pixels where the old fingerprint
    exists and that lie within `support_m` of a used report (no extrapolation, no new pixels).
    """
    db = db_old.copy()
    U_ = unlab.rsrp
    cells = range(U_.shape[1]) if cells is None else cells
    for _ in range(iters):
        est, spread = db.locate(U_, return_spread=True)
        if track_id is not None and (track_id >= 0).any():
            est = hmm_track_positions(db, U_, track_id, t_s)
        conf = spread <= np.nanquantile(spread, keep_frac)
        g = db.nearest(est, res_m)
        dif = U_ - db.F[g]
        with np.errstate(all="ignore"):
            off = np.nan_to_num(np.nanmedian(np.where(np.isfinite(dif), dif, np.nan), axis=1))
        new = db.copy()
        for c in cells:
            ok = conf & np.isfinite(U_[:, c]) & np.isfinite(db_old.F[g, c])
            if ok.sum() < min_n:
                continue
            P = est[ok]
            r = U_[ok, c] - off[ok] - db_old.F[g[ok], c]
            rows = np.where(np.isfinite(db_old.F[:, c]))[0]
            near = np.min(np.hypot(*(db.pts[rows, None, :] - P[None, ::max(1, len(P) // 300), :])
                                   .transpose(2, 0, 1)), 1) < support_m
            rows = rows[near]
            if len(rows):
                new.F[rows, c] = db_old.F[rows, c] + gp_fit_predict(P, r, db.pts[rows], **gp)
        db = new
    return db


# ---------------------------------------------------------------- coverage-aware policy (v6)
def coverage(ctx: UpdateContext, pseudo: np.ndarray, conf: np.ndarray, cid: int,
             radius_m: float = 60.0, level_dbm: float = -110.0) -> tuple:
    """MDT coverage of a new cell's predicted service area, from UNLABELLED reports only.
    Service area S_c: affected grid points where the calibrated model predicts the cell at or above
    `level_dbm`. kappa_c = share of S_c within `radius_m` of a confidently placed report that hears c.
    Returns (kappa, |S_c|, number of confident reports hearing c)."""
    from scipy.spatial import cKDTree
    rows = np.where(ctx.affected)[0]
    pred = _twin_base(ctx)[cid]
    S = ctx.db_old.pts[rows[pred >= level_dbm]]
    hear = conf & np.isfinite(ctx.unlab.rsrp[:, cid]) & np.isfinite(pseudo).all(1)
    if len(S) == 0:
        return 1.0, 0, int(hear.sum())
    if not hear.any():
        return 0.0, len(S), 0
    d, _ = cKDTree(pseudo[hear]).query(S)
    return float(np.mean(d <= radius_m)), len(S), int(hear.sum())


def policy(ctx: UpdateContext, cm_db: FingerprintDB | None, learned_db: FingerprintDB | None,
           diag: dict | None, kappa0: float, **cov) -> tuple:
    """Coverage-aware fingerprint update (CAFU).
    Rule 1, reconfigured existing cell with a CM record: raw configuration delta (keeps the stored
            shadowing; equivalent to re-survey in E4).
    Rule 2, new cell: calibrated propagation-model prediction in the affected area.
    Rule 3, new cell whose MDT coverage kappa_c >= kappa0: replace Rule 2 by the residual-corrected
            column of `learned_db` (U-Net or GP on pseudo-labelled reports).
    Cells left at Rule 2 are returned as drive requests."""
    db = twin(ctx)
    info = {"kappa": {}, "learned": [], "drive_request": []}
    for cid in ctx.changed:
        if cid not in ctx.new_cells and cm_db is not None:
            db.F[:, cid] = cm_db.F[:, cid]
    for cid in ctx.new_cells:
        k, nS, nh = coverage(ctx, diag["pseudo0"], diag["conf0"], cid, **cov) if diag else (0.0, 0, 0)
        info["kappa"][int(cid)] = [round(k, 4), nS, nh]
        if learned_db is not None and k >= kappa0:
            db.F[:, cid] = learned_db.F[:, cid]; info["learned"].append(int(cid))
        else:
            info["drive_request"].append(int(cid))
    return db, info
