"""Drift monitor for UNREPORTED changes (no CM event): detect, localise, infer, update.

1. Per-cell consistency monitor: for unlabelled reports, residual between the observed RSRP of
   cell c and the DB fingerprint of c at the report's pseudo-position (offset-corrected).
   The monitor statistic is the median |residual| per cell; an alarm fires when a cell's
   statistic rises by more than `alarm_db` over its own baseline period.
2. Blind CM inference: for the alarmed cell, search candidate configuration deltas
   (azimuth, tilt, power) in the twin and keep the one whose predicted RSRP change best
   explains the observed change at the pseudo-positions.
3. The inferred delta drives the same delta-update used for CM events.
"""
from __future__ import annotations

import copy

import numpy as np

from .fingerprint import FingerprintDB


def cell_residual_stats(db: FingerprintDB, rsrp: np.ndarray, res_m: float,
                        keep_frac: float = 0.5, min_n: int = 30, loo: bool = False) -> np.ndarray:
    """Median |obs - DB at pseudo-position| per cell, after per-report offset removal.
    Pseudo-positions come from leave-nothing-out kNN (loo=False) or, for each cell, from kNN
    and offset estimation WITHOUT that cell (loo=True, audit F20); only confident reports."""
    if loo:
        out = np.full(rsrp.shape[1], np.nan)
        seen = np.isfinite(rsrp).sum(0) >= min_n
        for c in np.where(seen & db.known_cols)[0]:
            keep = np.ones(rsrp.shape[1], bool); keep[c] = False
            est, spread = db.locate(rsrp, cols=keep, return_spread=True)
            conf = spread <= np.nanquantile(spread, keep_frac)
            g = db.nearest(est, res_m)
            dif = rsrp[:, keep] - db.F[g][:, keep]
            with np.errstate(all="ignore"):
                off = np.nan_to_num(np.nanmedian(np.where(np.isfinite(dif), dif, np.nan), axis=1))
            ok = conf & np.isfinite(rsrp[:, c]) & np.isfinite(db.F[g, c])
            if ok.sum() >= min_n:
                out[c] = np.median(np.abs(rsrp[ok, c] - db.F[g[ok], c] - off[ok]))
        return out
    est, spread = db.locate(rsrp, return_spread=True)
    conf = spread <= np.nanquantile(spread, keep_frac)
    g = db.nearest(est, res_m)
    F = db.F[g]
    dif = rsrp - F
    with np.errstate(all="ignore"):
        off = np.nan_to_num(np.nanmedian(np.where(np.isfinite(dif), dif, np.nan), axis=1))
    out = np.full(rsrp.shape[1], np.nan)
    for c in range(rsrp.shape[1]):
        ok = conf & np.isfinite(rsrp[:, c]) & np.isfinite(F[:, c])
        if ok.sum() >= min_n:
            out[c] = np.median(np.abs(dif[ok, c] - off[ok]))
    return out


def detect(stat_before: np.ndarray, stat_after: np.ndarray, alarm_db: float = 1.5):
    """Return (alarmed cell or None, rise per cell)."""
    rise = stat_after - stat_before
    if np.all(np.isnan(rise)):
        return None, rise
    c = int(np.nanargmax(rise))
    return (c if rise[c] > alarm_db else None), rise


def infer_delta(twin, db_old: FingerprintDB, rsrp: np.ndarray, cid: int, res_m: float,
                az_grid=range(-90, 91, 10), tilt_grid=range(-4, 9, 2), p_grid=(-6, -3, 0, 3),
                keep_frac: float = 0.5):
    """Blind CM inference for one cell.  Pseudo-positions are taken WITHOUT the suspect cell.
    Observed change = obs_c - DB_old_c at pseudo-position (offset-corrected).  Each candidate
    delta gives a twin-predicted change; the best candidate minimises the median abs error."""
    keep = np.ones(rsrp.shape[1], bool)
    keep[cid] = False
    est, spread = db_old.locate(rsrp, cols=keep, return_spread=True)
    conf = spread <= np.nanquantile(spread, keep_frac)
    g = db_old.nearest(est, res_m)
    old = db_old.F[g, cid]
    dif = rsrp[:, keep] - db_old.F[g][:, keep]
    with np.errstate(all="ignore"):
        off = np.nan_to_num(np.nanmedian(np.where(np.isfinite(dif), dif, np.nan), axis=1))
    ok = conf & np.isfinite(rsrp[:, cid]) & np.isfinite(old)
    if ok.sum() < 30:
        return None, {}
    obs_delta = rsrp[ok, cid] - off[ok] - old[ok]
    P = db_old.pts[g[ok]]
    base_cell = twin.view.cells[cid]
    before = twin.predict(cid, P)
    best, best_loss, losses = (0, 0, 0), np.inf, {}
    for daz in az_grid:
        for dt in tilt_grid:
            for dp in p_grid:
                c = copy.copy(base_cell)
                c.az_deg = (base_cell.az_deg + daz) % 360
                c.tilt_deg = base_cell.tilt_deg + dt
                c.p_re_dbm = base_cell.p_re_dbm + dp
                twin.view.cells[cid] = c
                pred = twin.predict(cid, P) - before
                twin.view.cells[cid] = base_cell
                loss = float(np.median(np.abs(obs_delta - pred)))
                losses[(daz, dt, dp)] = loss
                if loss < best_loss:
                    best, best_loss = (daz, dt, dp), loss
    return {"az": float(best[0]), "tilt": float(best[1]), "p": float(best[2])}, \
        {"loss_db": best_loss, "loss_no_change_db": losses.get((0, 0, 0)), "n": int(ok.sum())}
