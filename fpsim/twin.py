"""Digital twin of the radio network.

The twin knows: the building raster (city model), the CM view of each cell (site position
with error, azimuth with error, tilt, power).  It does NOT know: shadowing, per-cell bias,
the true building-crossing loss.  It is calibrated on the historical fingerprint DB of
cells that did not change.
"""
from __future__ import annotations

import copy

import numpy as np

from .fingerprint import FingerprintDB
from .network import Network
from .propagation import PropagationModel


def cm_view(net: Network, rng: np.random.Generator, pos_sigma_m: float = 20.0,
            az_sigma_deg: float = 5.0) -> Network:
    """Configuration-management view of a network: estimated site positions and azimuths,
    no knowledge of per-cell bias.  Position error is per site (shared by its sectors)."""
    v = copy.deepcopy(net)
    off = {}
    for c in v.cells:
        if c.site_id not in off:
            off[c.site_id] = rng.normal(0, pos_sigma_m, 2)
        c.x += off[c.site_id][0]
        c.y += off[c.site_id][1]
        c.az_deg = (c.az_deg + rng.normal(0, az_sigma_deg)) % 360
        c.bias_db = 0.0
    return v


def apply_deltas(net: Network, deltas: dict, activate: list = ()) -> Network:
    """CM event as deltas {cid: {"tilt": +deg, "az": +deg, "p": +dB}} plus cells to activate.
    Applied identically to the true network and to the twin's CM view."""
    v = copy.deepcopy(net)
    for cid, d in deltas.items():
        c = v.cells[cid]
        c.tilt_deg += d.get("tilt", 0.0)
        c.az_deg = (c.az_deg + d.get("az", 0.0)) % 360
        c.p_re_dbm += d.get("p", 0.0)
    for cid in activate:
        v.cells[cid].active = True
    return v


class DigitalTwin:
    """pos_sigma_m / n_mc: uncertainty-aware prediction.  Features are averaged over n_mc
    perturbations of each site position (std pos_sigma_m), using a FIXED seed so that the
    before/after twins share the same draws and their deltas stay consistent.  This turns the
    hard LoS/NLoS switch of a geometric model into a soft, expected transition."""

    def __init__(self, scene, view: Network, k_bldg_db: float = 1.0, max_bldg_db: float = 15.0,
                 pos_sigma_m: float = 0.0, n_mc: int = 1, mc_seed: int = 123):
        self.scene, self.view = scene, view
        self.model = PropagationModel(scene, k_bldg_db=0.0, truth=False)
        self.max_runs = 6
        # calibration parameters: rsrp = base + a + b*min(runs, max_runs) + c_cell
        self.a, self.b = 0.0, -k_bldg_db
        self.w = np.zeros(3)          # model-tuning corrections: slope, gain weight, LoS step
        self.tune = "auto"            # True | False | "auto" (hidden-cell cross-validation)
        self.c = {}
        self.pos_sigma, self.n_mc = pos_sigma_m, max(1, n_mc)
        rng = np.random.default_rng(mc_seed)
        self._mc = rng.normal(0, 1, (self.n_mc, 2)) if self.n_mc > 1 else np.zeros((1, 2))

    def _one(self, cell, pts):
        base, los, runs = self.model.components(cell, pts)
        dx, dy = pts[:, 0] - cell.x, pts[:, 1] - cell.y
        d3 = np.sqrt(dx ** 2 + dy ** 2 + (cell.h - 1.5) ** 2)
        from .network import antenna_gain_db
        g = antenna_gain_db(cell, dx, dy)
        extra = np.stack([np.log10(np.maximum(d3, 10.0)) - 2.5, g, los.astype(float)], 1)
        return base, np.minimum(runs, self.max_runs).astype(float), extra

    def features(self, cid: int, pts: np.ndarray):
        """Returns (base, runs, extra) with extra = [log10 d - 2.5, antenna gain, LoS]: the
        regressors of model tuning (slope, gain weight, LoS step corrections)."""
        cell = self.view.cells[cid]
        if self.n_mc == 1 or self.pos_sigma == 0:
            return self._one(cell, pts)
        acc = None
        for off in self._mc:
            c = copy.copy(cell)
            c.x, c.y = cell.x + self.pos_sigma * off[0], cell.y + self.pos_sigma * off[1]
            r = self._one(c, pts)
            acc = r if acc is None else tuple(a + b for a, b in zip(acc, r))
        return tuple(a / self.n_mc for a in acc)

    def predict(self, cid: int, pts: np.ndarray, use_cell_offset: bool = True) -> np.ndarray:
        base, runs, extra = self.features(cid, pts)
        off = self.c.get(cid, 0.0) if use_cell_offset else 0.0
        return base + self.a + self.b * runs + extra @ self.w + off

    def refine_sites(self, db: FingerprintDB, cells: list, max_pts: int = 800,
                     coarse=(60.0, 20.0), fine=(10.0, 5.0), rng=None) -> dict:
        """Geometry calibration: per-site position search that minimises the per-cell-centred
        residual variance between the historical DB and the twin's deterministic prediction.
        Only sites with history (cells in `cells`) are refined.  Returns {site: (dx, dy)}."""
        rng = rng or np.random.default_rng(1)
        by_site = {}
        for cid in cells:
            by_site.setdefault(self.view.cells[cid].site_id, []).append(cid)
        moves = {}
        for sid, cids in by_site.items():
            data = []
            for cid in cids:
                col = db.F[:, cid]
                ok = np.where(np.isfinite(col) & (col > -115))[0]
                if len(ok):
                    ok = rng.choice(ok, min(max_pts, len(ok)), replace=False)
                    data.append((cid, db.pts[ok], col[ok]))
            if not data:
                continue
            x0, y0 = self.view.cells[cids[0]].x, self.view.cells[cids[0]].y

            def cost(dx, dy):
                tot = 0.0
                for cid, P, y in data:
                    c = copy.copy(self.view.cells[cid])
                    c.x, c.y = x0 + dx, y0 + dy
                    base, los, runs = self.model.components(c, P)
                    r = y - base
                    tot += ((r - r.mean()) ** 2).sum()
                return tot

            best = (0.0, 0.0)
            for span, step in (coarse, fine):
                cand = [(best[0] + a, best[1] + b) for a in np.arange(-span, span + 1e-6, step)
                        for b in np.arange(-span, span + 1e-6, step)]
                best = min(cand, key=lambda d: cost(*d))
            for c in self.view.cells:
                if c.site_id == sid:
                    c.x, c.y = x0 + best[0], y0 + best[1]
            moves[sid] = best
        return moves

    def calibrate(self, db: FingerprintDB, cells: list, max_pts: int = 3000,
                  ridge: float = 10.0, rng=None, min_gain_db: float = 0.5) -> dict:
        """Calibrate; with self.tune == "auto", model tuning (slope, gain weight, LoS step) is
        kept only if it lowers the 2-fold HIDDEN-CELL cross-validation RMSE by > min_gain_db.
        Hidden cells are predicted with the median offset of the fitted cells, as a new cell is."""
        if self.tune != "auto":
            return self._calibrate(db, cells, max_pts, ridge, rng)
        rng = rng or np.random.default_rng(0)
        perm = list(rng.permutation(cells))
        folds = [perm[::2], perm[1::2]]
        cv = {}
        for tune in (False, True):
            self.tune = tune
            err = []
            for a, b in ((0, 1), (1, 0)):
                self._calibrate(db, folds[a], max_pts, ridge, np.random.default_rng(1))
                med = float(np.median(list(self.c.values())))
                for cid in folds[b]:
                    col = db.F[:, cid]
                    ok = np.isfinite(col) & (col > -115)
                    if ok.sum():
                        self.c[cid] = med
                        err.append(self.predict(cid, db.pts[ok]) - col[ok])
            cv[tune] = float(np.sqrt(np.mean(np.concatenate(err) ** 2)))
        self.tune = bool(cv[False] - cv[True] > min_gain_db)
        out = self._calibrate(db, cells, max_pts, ridge, rng)
        out.update({"tuned": self.tune, "cv_rmse_no_tune_db": cv[False], "cv_rmse_tune_db": cv[True]})
        self.tune = "auto"
        return out

    def _calibrate(self, db: FingerprintDB, cells: list, max_pts: int = 3000,
                   ridge: float = 10.0, rng=None) -> dict:
        """Least squares on (a, b, w, c_i) using historical DB columns of `cells`:
        y - base = a + b*runs + w . [log10 d, gain, LoS] + c_i      (w only if self.tune)

        Only entries above -115 dBm are used to limit floor/top-N censoring bias.
        b is constrained <= 0 (a building cannot add power)."""
        rng = rng or np.random.default_rng(0)
        rows, y, cid_idx = [], [], []
        for k, cid in enumerate(cells):
            col = db.F[:, cid]
            ok = np.where(np.isfinite(col) & (col > -115))[0]
            if len(ok) == 0:
                continue
            ok = rng.choice(ok, min(max_pts, len(ok)), replace=False)
            base, runs, extra = self.features(cid, db.pts[ok])
            rows.append(np.column_stack([np.ones_like(runs), runs, extra]))
            y.append(col[ok] - base)
            cid_idx.append(np.full(len(ok), k))
        X, Y, K = np.concatenate(rows), np.concatenate(y), np.concatenate(cid_idx)
        n, p = len(cells), X.shape[1]
        Xc = np.zeros((len(X), p + n))
        Xc[:, :p] = X
        Xc[np.arange(len(X)), p + K] = 1.0
        free = np.ones(p + n, bool)
        if not self.tune:
            free[2:p] = False
        reg = np.diag([0.0] * p + [ridge] * n)

        def solve(mask):
            A = Xc[:, mask]
            try:
                t = np.linalg.solve(A.T @ A + reg[np.ix_(mask, mask)], A.T @ Y)
            except np.linalg.LinAlgError:     # degenerate calibration set (v5): least squares
                t = np.linalg.lstsq(A.T @ A + reg[np.ix_(mask, mask)], A.T @ Y, rcond=None)[0]
            th = np.zeros(p + n)
            th[mask] = t
            return th

        theta = solve(free)
        if theta[1] > 0:
            # censoring can flip the sign of the building-crossing coefficient: fix b = 0
            free[1] = False
            theta = solve(free)
        self.a, self.b, self.w = theta[0], theta[1], theta[2:p].copy()
        self.c = {cid: theta[p + k] for k, cid in enumerate(cells)}
        resid = Y - Xc @ theta
        return {"a": float(self.a), "b": float(self.b), "w_slope_db_per_dec": float(self.w[0]),
                "w_gain": float(self.w[1]), "w_los_db": float(self.w[2]),
                "rmse_db": float(np.sqrt(np.mean(resid ** 2))), "n": int(len(Y))}
