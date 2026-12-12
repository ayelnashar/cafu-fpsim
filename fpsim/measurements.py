"""Measurement generators: drive test / scanner, MDT-like UE reports, PRUs.

Unlabelled samples keep their true position in `_truth_pos` for EVALUATION ONLY; update
methods must never read it (enforced by convention and by `Meas.pos` returning None).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .network import Network
from .propagation import PropagationModel

FLOOR_DBM = -124.0


@dataclass
class Meas:
    rsrp: np.ndarray                  # [N, C] dBm, NaN = not reported
    labelled: bool
    _truth_pos: np.ndarray            # [N, 2]

    @property
    def pos(self):
        return self._truth_pos if self.labelled else None

    def __len__(self):
        return len(self.rsrp)

    def subset(self, idx) -> "Meas":
        return Meas(self.rsrp[idx], self.labelled, self._truth_pos[idx])


def measure(model: PropagationModel, net: Network, pts: np.ndarray, rng: np.random.Generator,
            noise_db: float = 3.0, n_avg: int = 1, max_report: int | None = 8,
            floor_dbm: float = FLOOR_DBM, quant_db: float = 1.0, labelled: bool = True,
            true_map: np.ndarray | None = None) -> Meas:
    """Noisy RSRP reports.  max_report=None -> scanner (all detectable cells)."""
    r = model.rsrp_matrix(net, pts) if true_map is None else true_map.copy()
    r = r + rng.normal(0, noise_db / np.sqrt(n_avg), r.shape)
    r[r < floor_dbm] = np.nan
    if max_report is not None:
        filled = np.where(np.isnan(r), -np.inf, r)
        order = np.argsort(-filled, axis=1)
        drop = order[:, max_report:]
        np.put_along_axis(r, drop, np.nan, axis=1)
    if quant_db:
        r = np.round(r / quant_db) * quant_db
    return Meas(r, labelled, pts.copy())


def random_street_points(scene, n: int, rng: np.random.Generator, region: np.ndarray | None = None,
                         jitter: bool = True) -> np.ndarray:
    """Uniform outdoor points; region = optional boolean mask over scene.grid_points()."""
    g = scene.grid_points()
    if region is not None:
        g = g[region]
    idx = rng.integers(0, len(g), n)
    p = g[idx].astype(float)
    if jitter:
        p += rng.uniform(-scene.res_m / 2, scene.res_m / 2, p.shape)
    return p


def street_tracks(scene, n_tracks: int, track_len: int, rng: np.random.Generator,
                  step_m: float, momentum: float = 0.8, off_grid: bool = True):
    """Random walks along street pixels (4-neighbour moves, direction momentum).
    One report every `step_m` metres of walk.  Returns pts [n_tracks*track_len, 2]."""
    street = scene.heights == 0
    ny, nx = street.shape
    si, sj = np.where(street)
    moves = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    per = max(1, int(round(step_m / scene.res_m)))
    out = np.empty((n_tracks * track_len, 2))
    for t in range(n_tracks):
        k = rng.integers(len(si))
        i, j = si[k], sj[k]
        d = moves[rng.integers(4)]
        for r in range(track_len):
            for _ in range(per):
                ok = [m for m in moves if 0 <= i + m[0] < ny and 0 <= j + m[1] < nx
                      and street[i + m[0], j + m[1]] and m != (-d[0], -d[1])]
                if not ok:
                    d = (-d[0], -d[1])
                    continue
                if d not in ok or rng.random() > momentum:
                    d = ok[rng.integers(len(ok))]
                i, j = i + d[0], j + d[1]
            out[t * track_len + r] = scene.origin[0] + (j + 0.5) * scene.res_m, \
                scene.origin[1] + (i + 0.5) * scene.res_m
    if off_grid:   # continuous positions: uniform sub-pixel offset per report
        out += rng.uniform(-scene.res_m / 2, scene.res_m / 2, out.shape)
    return out


def indoor_points(scene, n: int, rng: np.random.Generator, max_depth_m: float = 15.0):
    """Points inside buildings within max_depth_m of a street (where most MDT reports are)."""
    from scipy.ndimage import distance_transform_edt
    depth = distance_transform_edt(scene.heights > 0) * scene.res_m
    ii, jj = np.where((scene.heights > 0) & (depth <= max_depth_m))
    k = rng.integers(0, len(ii), n)
    p = np.stack([scene.origin[0] + (jj[k] + 0.5) * scene.res_m,
                  scene.origin[1] + (ii[k] + 0.5) * scene.res_m], 1)
    return p + rng.uniform(-scene.res_m / 2, scene.res_m / 2, p.shape)


@dataclass
class MDT:
    """Unlabelled MDT-like collection.  track_id = -1 for isolated (point) reports."""
    meas: Meas
    track_id: np.ndarray
    t_s: np.ndarray
    indoor: np.ndarray


def make_mdt(model, net, scene, n: int, rng: np.random.Generator, indoor_frac: float = 0.0,
             pen_mu_db: float = 15.0, pen_sigma_db: float = 5.0, device_sigma_db: float = 0.0,
             track_frac: float = 0.0, track_len: int = 20, period_s: float = 5.0,
             speeds_mps=(1.4, 10.0)) -> MDT:
    """Mixture of (a) outdoor track reports, (b) indoor point reports, (c) outdoor point reports.
    Indoor reports get a building-entry loss N(pen_mu, pen_sigma) common to all cells plus
    N(0, 2) dB per cell; every UE gets a device offset N(0, device_sigma) common to its reports."""
    n_tr = int(track_frac * n) // track_len
    n_in = int(indoor_frac * n)
    n_out = n - n_tr * track_len - n_in
    pts, tid, ts, indoor, dev = [], [], [], [], []
    for t in range(n_tr):
        v = speeds_mps[rng.integers(len(speeds_mps))]
        p = street_tracks(scene, 1, track_len, rng, step_m=v * period_s)
        pts.append(p)
        tid.append(np.full(track_len, t))
        ts.append(np.arange(track_len) * period_s)
        indoor.append(np.zeros(track_len, bool))
        dev.append(np.full(track_len, rng.normal(0, device_sigma_db) if device_sigma_db else 0.0))
    if n_in:
        pts.append(indoor_points(scene, n_in, rng))
        tid.append(-np.ones(n_in, int)); ts.append(np.zeros(n_in)); indoor.append(np.ones(n_in, bool))
        dev.append(rng.normal(0, device_sigma_db, n_in) if device_sigma_db else np.zeros(n_in))
    if n_out:
        pts.append(random_street_points(scene, n_out, rng))
        tid.append(-np.ones(n_out, int)); ts.append(np.zeros(n_out)); indoor.append(np.zeros(n_out, bool))
        dev.append(rng.normal(0, device_sigma_db, n_out) if device_sigma_db else np.zeros(n_out))
    P = np.concatenate(pts)
    T = model.rsrp_matrix(net, P)
    ind = np.concatenate(indoor)
    off = np.concatenate(dev)
    off = off - np.where(ind, rng.normal(pen_mu_db, pen_sigma_db, len(P)), 0.0)
    T = T + off[:, None] + np.where(ind[:, None], rng.normal(0, 2.0, T.shape), 0.0)
    m = measure(model, net, P, rng, labelled=False, true_map=T)
    return MDT(m, np.concatenate(tid), np.concatenate(ts), ind)
