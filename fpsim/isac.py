"""Monostatic ISAC change detection at gNB sites (SIMULATED, simplified).

Model: each sensing gNB scans the horizontal plane with narrow beams; per azimuth bin it
reports the range of the first strong reflector (first building facade on the ray).  A change
is declared where the current first-hit range differs from the baseline clutter map (the
sensing-side analogue of a channel knowledge map).  Detected facade points from one or more
gNBs are fused into an axis-aligned footprint estimate that updates the twin's city model.

Assumptions stated explicitly (to be reported in the paper):
  * radar-equation SNR with a fixed facade RCS per resolution cell; detection if SNR > thr
  * range error ~ N(0, sigma_r); no multipath ghosts, no moving clutter
  * building height from an elevation scan is modelled as true height + N(0, sigma_h)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .scene import Scene


@dataclass
class SensingParams:
    fc_ghz: float = 3.5
    bw_hz: float = 100e6
    p_tx_dbm: float = 46.0
    g_ant_dbi: float = 25.0       # massive-MIMO array gain, Tx = Rx
    nf_db: float = 7.0
    rcs_dbsm: float = 10.0        # facade RCS per range-azimuth cell
    snr_thr_db: float = 13.0
    az_step_deg: float = 0.5
    r_max_m: float = 600.0
    sigma_r_m: float = 1.5
    sigma_h_m: float = 5.0
    h_scan_m: float = 10.0        # height of the horizontal scan plane


def first_hits(scene: Scene, x: float, y: float, p: SensingParams):
    az = np.radians(np.arange(0, 360, p.az_step_deg))
    r = np.arange(scene.res_m, p.r_max_m, scene.res_m / 2)
    X = x + np.cos(az)[:, None] * r[None, :]
    Y = y + np.sin(az)[:, None] * r[None, :]
    inside = (X >= 0) & (Y >= 0) & (X < scene.size_xy[0]) & (Y < scene.size_xy[1])
    i, j = scene.to_ij(np.stack([X, Y], -1))
    hit = (scene.heights[i, j] > p.h_scan_m) & inside
    # ignore the gNB's own rooftop building (first 20 m)
    hit[:, r < 20] = False
    first = np.where(hit.any(1), r[np.argmax(hit, 1)], np.inf)
    return az, first


def snr_db(r: np.ndarray, p: SensingParams) -> np.ndarray:
    lam = 3e8 / (p.fc_ghz * 1e9)
    noise = -174 + 10 * np.log10(p.bw_hz) + p.nf_db
    return (p.p_tx_dbm + 2 * p.g_ant_dbi + 20 * np.log10(lam) + p.rcs_dbsm
            - 30 * np.log10(4 * np.pi) - 40 * np.log10(np.maximum(r, 1.0)) - noise)


def visible_pixels(scene: Scene, x: float, y: float, h: float, r_max: float):
    """3D visibility of each raster pixel's top surface from a sensor at (x, y, h).

    Returns (pix_xy [P,2], visible bool[P], range [P]) for pixels within r_max.
    """
    g = scene.grid_points(outdoor_only=False)
    d = np.hypot(g[:, 0] - x, g[:, 1] - y)
    sel = (d < r_max) & (d > 20)
    g, d = g[sel], d[sel]
    ht = np.maximum(scene.height_at(g), 1.5) + 0.5
    step = scene.res_m / 2
    k = int(np.ceil(r_max / step)) + 2
    t = np.linspace(0, 1, k)[None, :]
    xs = x + (g[:, 0:1] - x) * t
    ys = y + (g[:, 1:2] - y) * t
    zs = h + (ht[:, None] - h) * t
    i, j = scene.to_ij(np.stack([xs, ys], -1))
    hb = scene.heights[i, j]
    near_target = d[:, None] * (1 - t) < scene.res_m       # ignore the target pixel itself
    near_sensor = d[:, None] * t < 20                        # and the sensor's own rooftop
    blocked = (hb > zs) & ~near_target & ~near_sensor
    return g, ~blocked.any(1), d


def detect_changes(scene_baseline: Scene, scene_now: Scene, sensors: list, p: SensingParams,
                   rng: np.random.Generator, dh_thr_m: float = 3.0):
    """Occupancy-change detection: pixels visible to a sensing gNB whose top-surface height
    differs from the baseline map (the sensing-side channel knowledge map) by > dh_thr_m.

    sensors: list of (x, y, h).  Returns detected change points (x, y) with range noise.
    """
    pts = []
    for (x, y, h) in sensors:
        g, vis, d = visible_pixels(scene_now, x, y, h, p.r_max_m)
        dh = np.abs(scene_now.height_at(g) - scene_baseline.height_at(g))
        det = vis & (dh > dh_thr_m) & (snr_db(d, p) > p.snr_thr_db)
        q = g[det]
        if len(q):
            u = (q - [x, y]) / np.linalg.norm(q - [x, y], axis=1, keepdims=True)
            q = q + u * rng.normal(0, p.sigma_r_m, (len(q), 1))
            pts.append(q)
    return np.concatenate(pts) if pts else np.zeros((0, 2))


def estimate_building(points: np.ndarray, true_h: float, p: SensingParams,
                      rng: np.random.Generator, min_pts: int = 5, depth_pad_m: float = 10.0):
    """Axis-aligned footprint from facade points (robust percentiles), padded; height from
    the modelled elevation scan."""
    if len(points) < min_pts:
        return None
    lo = np.percentile(points, 2, axis=0) - depth_pad_m / 2
    hi = np.percentile(points, 98, axis=0) + depth_pad_m / 2
    h = max(3.0, true_h + rng.normal(0, p.sigma_h_m))
    return {"x0": lo[0], "y0": lo[1], "w": hi[0] - lo[0], "d": hi[1] - lo[1], "h": h,
            "n_points": int(len(points))}


def footprint_iou(est: dict, true: dict) -> float:
    ax0, ay0, ax1, ay1 = est["x0"], est["y0"], est["x0"] + est["w"], est["y0"] + est["d"]
    bx0, by0, bx1, by1 = true["x0"], true["y0"], true["x0"] + true["w"], true["y0"] + true["d"]
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    return inter / (est["w"] * est["d"] + true["w"] * true["d"] - inter)
