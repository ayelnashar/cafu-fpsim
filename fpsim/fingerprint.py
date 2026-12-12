"""Grid fingerprint database and weighted-kNN positioning."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .measurements import Meas

FILL_DBM = -130.0


@dataclass
class FingerprintDB:
    pts: np.ndarray        # [G, 2] grid point coordinates
    F: np.ndarray          # [G, C] mean RSRP, NaN = cell not present

    def copy(self) -> "FingerprintDB":
        return FingerprintDB(self.pts.copy(), self.F.copy())

    @property
    def known_cols(self) -> np.ndarray:
        return np.isfinite(self.F).any(axis=0)

    def nearest(self, pts: np.ndarray, res_m: float) -> np.ndarray:
        """Index of the nearest DB grid point (grid is regular, so use a hash)."""
        key = {tuple(np.round(p / res_m - 0.5).astype(int)): k for k, p in enumerate(self.pts)}
        ok = np.isfinite(pts).all(1)
        ij = np.round(np.where(ok[:, None], pts, 0.0) / res_m - 0.5).astype(int)
        out = np.array([key.get(tuple(q), -1) if o else -2 for q, o in zip(ij, ok)], dtype=int)
        if (out == -1).any():  # off-street point: brute-force nearest
            bad = np.where(out == -1)[0]
            for b in bad:
                out[b] = int(np.argmin(((self.pts - pts[b]) ** 2).sum(1)))
        out[out == -2] = -1      # no-fix input (NaN) -> -1, never row 0 (audit V09)
        return out

    @classmethod
    def from_survey(cls, grid_pts: np.ndarray, passes: list) -> "FingerprintDB":
        """Average several labelled scanner passes taken exactly on grid points."""
        stack = np.stack([p.rsrp for p in passes])
        with np.errstate(invalid="ignore"):
            F = np.nanmean(stack, axis=0)
        return cls(grid_pts.copy(), F)

    def _d2(self, rsrp, cols, offset_invariant, chunk=512):
        """Yield (slice, d2 [b, G]) mean squared dB distance over each query's reported cells.
        offset_invariant: remove the per-query mean difference (unknown common offset such as
        building-entry loss or a device bias) before taking the distance."""
        D = np.where(np.isfinite(self.F[:, cols]), self.F[:, cols], FILL_DBM)
        D2 = D ** 2
        for s in range(0, len(rsrp), chunk):
            q = rsrp[s:s + chunk][:, cols]
            M = np.isfinite(q).astype(float)
            qv = np.where(M > 0, q, 0.0)
            n = np.maximum(M.sum(1, keepdims=True), 1)
            ss = (qv ** 2).sum(1, keepdims=True) - 2 * qv @ D.T + M @ D2.T
            if offset_invariant:
                sd = qv.sum(1, keepdims=True) - M @ D.T
                ss = ss - sd ** 2 / n
            yield slice(s, s + chunk), ss / n

    def candidates(self, rsrp, cols=None, k=30, offset_invariant=False):
        """Top-k grid candidates per query: (idx [N,k], d2 [N,k])."""
        cols = self.known_cols if cols is None else (cols & self.known_cols)
        I = np.empty((len(rsrp), k), int)
        V = np.empty((len(rsrp), k))
        for sl, d2 in self._d2(rsrp, cols, offset_invariant):
            # deterministic order (audit V12): distance rounded to 1e-6 dB^2, ties broken by grid
            # index, so the result does not depend on BLAS summation order or argpartition
            key = np.round(d2, 6)
            kth = np.partition(key, k - 1, axis=1)[:, k - 1:k]
            cand = np.where(key <= kth, key, np.inf)
            idx = np.argsort(cand, axis=1, kind="stable")[:, :k]
            I[sl], V[sl] = idx, np.take_along_axis(d2, idx, 1)
        return I, V

    def locate(self, rsrp: np.ndarray, cols: np.ndarray | None = None, k: int = 5,
               chunk: int = 512, return_spread: bool = False, offset_invariant: bool = False,
               nofix: bool = True):
        """Weighted kNN in signal space over the cells reported by each query.

        cols: boolean [C] mask of columns the engine may use (default: known cells).
        return_spread: also return the RMS distance (m) of the k neighbours from the estimate,
        a label-free confidence proxy.
        """
        idx, dk = self.candidates(rsrp, cols, k, offset_invariant)
        w = 1.0 / (np.sqrt(np.maximum(dk, 0)) + 1e-3)
        est = (w[..., None] * self.pts[idx]).sum(1) / w.sum(1, keepdims=True)
        spread = np.sqrt(((self.pts[idx] - est[:, None]) ** 2).sum(-1).mean(1))
        if nofix:
            # a report with no cell usable by this DB carries no positional evidence: all grid
            # distances tie, so return "no fix" (NaN) instead of an average of arbitrary rows
            c = self.known_cols if cols is None else (cols & self.known_cols)
            none = ~np.isfinite(rsrp[:, c]).any(1)
            est[none] = np.nan
            spread[none] = np.nan
        return (est, spread) if return_spread else est


def hmm_track_positions(db: FingerprintDB, rsrp: np.ndarray, track_id: np.ndarray,
                        t_s: np.ndarray, cols=None, k: int = 40, sig_db: float = 4.0,
                        vmax_mps: float = 15.0, slack_m: float = 30.0,
                        offset_invariant: bool = False):
    """Map-matching of MDT tracks on the fingerprint grid (beam-pruned Viterbi).

    States per report = its k best grid candidates in signal space; emission
    log p = -d2 / (2 sig^2); transition log p = -max(0, step - vmax*dt)^2 / (2 slack^2).
    Point reports (track_id < 0) fall back to weighted kNN.  Returns positions [N, 2]."""
    est = db.locate(rsrp, cols, offset_invariant=offset_invariant)
    I, V = db.candidates(rsrp, cols, k, offset_invariant)
    for tid in np.unique(track_id[track_id >= 0]):
        rows = np.where(track_id == tid)[0]
        rows = rows[np.argsort(t_s[rows])]
        em = -V[rows] / (2 * sig_db ** 2)
        P = db.pts[I[rows]]                                   # [L, k, 2]
        score = em[0].copy()
        back = np.zeros((len(rows), k), int)
        for r in range(1, len(rows)):
            dt = max(t_s[rows[r]] - t_s[rows[r - 1]], 1e-3)
            step = np.linalg.norm(P[r - 1][:, None, :] - P[r][None, :, :], axis=-1)   # [k, k]
            tr = -np.maximum(0.0, step - vmax_mps * dt) ** 2 / (2 * slack_m ** 2)
            tot = score[:, None] + tr
            back[r] = np.argmax(tot, 0)
            score = tot[back[r], np.arange(k)] + em[r]
        path = np.empty(len(rows), int)
        path[-1] = int(np.argmax(score))
        for r in range(len(rows) - 1, 0, -1):
            path[r - 1] = back[r, path[r]]
        has_ev = np.isfinite(est[rows]).all(1)        # reports with at least one usable cell
        if not has_ev.any():                          # unanchored track: no positional evidence
            continue
        est[rows[has_ev]] = P[np.arange(len(rows)), path][has_ev]
    return est


def errors(est: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.hypot(*(est - truth).T)


def summary(err: np.ndarray) -> dict:
    """Accuracy over the queries that obtained a fix, plus availability (fraction with a fix).
    No-fix queries (NaN) are never assigned a coordinate; compare methods on common support
    with analysis.common_support()."""
    v = err[np.isfinite(err)]
    if len(v) == 0:
        return {"p50": float("nan"), "p67": float("nan"), "p95": float("nan"),
                "mean": float("nan"), "avail": 0.0, "n": int(len(err))}
    return {"p50": float(np.percentile(v, 50)), "p67": float(np.percentile(v, 67)),
            "p95": float(np.percentile(v, 95)), "mean": float(v.mean()),
            "avail": float(len(v) / len(err)), "n": int(len(err))}
