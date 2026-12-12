"""Site-specific propagation: TR 38.901 UMa path loss + raster LoS + building-crossing loss
+ spatially correlated shadowing.

This is the CPU reference backend. It stands in for ray tracing: the "true world" and the
"digital twin" both use it, but with different knowledge (see fpsim.twin). A Sionna RT backend
can replace it through the same `rsrp(cell, pts)` interface.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from .network import Cell, Network, antenna_gain_db
from .scene import Scene

C_LIGHT = 3e8


def pl_uma(d2d: np.ndarray, h_bs: float, h_ue: float, fc_ghz: float, los: np.ndarray) -> np.ndarray:
    """3GPP TR 38.901 Table 7.4.1-1, UMa, valid ~10 m to 5 km."""
    d2d = np.maximum(d2d, 10.0)
    d3d = np.sqrt(d2d ** 2 + (h_bs - h_ue) ** 2)
    d_bp = 4 * (h_bs - 1.0) * (h_ue - 1.0) * fc_ghz * 1e9 / C_LIGHT
    pl1 = 28.0 + 22 * np.log10(d3d) + 20 * np.log10(fc_ghz)
    pl2 = (28.0 + 40 * np.log10(d3d) + 20 * np.log10(fc_ghz)
           - 9 * np.log10(d_bp ** 2 + (h_bs - h_ue) ** 2))
    pl_los = np.where(d2d < d_bp, pl1, pl2)
    pl_nlos = 13.54 + 39.08 * np.log10(d3d) + 20 * np.log10(fc_ghz) - 0.6 * (h_ue - 1.5)
    return np.where(los, pl_los, np.maximum(pl_los, pl_nlos))


def pl_cost231(d2d: np.ndarray, h_bs: float, h_ue: float, fc_ghz: float, los: np.ndarray) -> np.ndarray:
    """COST-231 Hata (metropolitan, C = 3 dB) median loss, extended below 1 km for the stress
    test; LoS links get 10 dB less (an assumption of this stress model, not a standard)."""
    f = fc_ghz * 1e3
    d = np.maximum(d2d, 20.0) / 1e3
    a = (1.1 * np.log10(f) - 0.7) * h_ue - (1.56 * np.log10(f) - 0.8)
    pl = (46.3 + 33.9 * np.log10(f) - 13.82 * np.log10(h_bs) - a
          + (44.9 - 6.55 * np.log10(h_bs)) * np.log10(d) + 3.0)
    return pl - np.where(los, 10.0, 0.0)


def p_los_uma(d2d: np.ndarray, h_ue: float = 1.5) -> np.ndarray:
    """TR 38.901 UMa LoS probability (h_UT <= 13 m)."""
    d2d = np.maximum(d2d, 1.0)
    return np.where(d2d <= 18, 1.0, 18 / d2d + np.exp(-d2d / 63) * (1 - 18 / d2d))


def ray_obstruction(scene: Scene, bx: float, by: float, bh: float, pts: np.ndarray,
                    h_ue: float = 1.5, step_m: float | None = None, skip_m: float = 15.0):
    """March the 3D straight line BS->UE over the height raster.

    Returns (los: bool[N], runs: int[N]) where runs = number of distinct building
    crossings that block the direct line.
    """
    if len(pts) == 0:          # nothing to trace (e.g. an update that changes no pixel)
        return np.zeros(0, bool), np.zeros(0, int)
    step = step_m or scene.res_m / 2
    d = np.hypot(pts[:, 0] - bx, pts[:, 1] - by)
    # Batch-invariant sampling: every ray is sampled at multiples of `step` along its OWN
    # length (plus its end point), so a link's result does not depend on the other links in
    # the call.  Samples past a ray's end repeat its end point and are masked as invalid.
    k = int(np.ceil(d.max() / step)) + 2
    t = np.minimum(np.arange(k)[None, :] * step / np.maximum(d[:, None], 1e-9), 1.0)   # [N, K]
    xs = bx + (pts[:, 0:1] - bx) * t                            # [N, K]
    ys = by + (pts[:, 1:2] - by) * t
    zs = bh + (h_ue - bh) * t
    i, j = scene.to_ij(np.stack([xs, ys], axis=-1))
    hb = scene.heights[i, j]
    valid = (d[:, None] * t > skip_m) & (d[:, None] * (1 - t) > 2.0)
    blocked = (hb > zs) & valid
    los = ~blocked.any(axis=1)
    starts = blocked[:, 1:] & ~blocked[:, :-1]
    runs = starts.sum(axis=1) + blocked[:, 0]
    return los, runs


class PropagationModel:
    """RSRP generator.  `truth=True` adds shadowing and per-cell bias (the real world)."""

    def __init__(self, scene: Scene, k_bldg_db: float = 2.0, max_bldg_db: float = 15.0,
                 shadow_corr_m: float = 50.0, sigma_los: float = 4.0, sigma_nlos: float = 6.0,
                 truth: bool = True, seed: int = 0, h_ue: float = 1.5,
                 steer_insensitive: float = 0.0, pl_family: str = "uma"):
        """Stress-test options (truth only; the twin always uses UMa and full steering):
        steer_insensitive f: a share f of received power keeps the AS-PLANNED antenna gain
            (scattering that does not follow later steering): G_eff = f*G_ref + (1-f)*G_now
            in linear power.  Power changes still affect both shares.
        pl_family: "uma" (TR 38.901) or "cost231" (COST-231 Hata, an independent family)."""
        self.steer_f, self.pl_family = float(steer_insensitive), pl_family
        self.scene = scene
        self.k_bldg_db, self.max_bldg_db = k_bldg_db, max_bldg_db
        self.corr, self.sig_los, self.sig_nlos = shadow_corr_m, sigma_los, sigma_nlos
        self.truth, self.seed, self.h_ue = truth, seed, h_ue
        self._shadow = {}

    def shadow_field(self, site_id: int) -> np.ndarray:
        """Unit-variance correlated Gaussian field, persistent per site (environment-bound)."""
        if site_id not in self._shadow:
            rng = np.random.default_rng(10_000 * self.seed + site_id)
            w = rng.standard_normal(self.scene.heights.shape)
            f = gaussian_filter(w, sigma=self.corr / self.scene.res_m / 2, mode="wrap")
            self._shadow[site_id] = f / f.std()
        return self._shadow[site_id]

    def components(self, cell: Cell, pts: np.ndarray):
        dx, dy = pts[:, 0] - cell.x, pts[:, 1] - cell.y
        d2d = np.hypot(dx, dy)
        los, runs = ray_obstruction(self.scene, cell.x, cell.y, cell.h, pts, self.h_ue)
        base = (cell.p_re_dbm + antenna_gain_db(cell, dx, dy, self.h_ue)
                - pl_uma(d2d, cell.h, self.h_ue, cell.freq_ghz, los))
        return base, los, runs

    def rsrp(self, cell: Cell, pts: np.ndarray) -> np.ndarray:
        base, los, runs = self.components(cell, pts)
        if self.truth and (self.steer_f > 0 or self.pl_family != "uma"):
            dx, dy = pts[:, 0] - cell.x, pts[:, 1] - cell.y
            d2d = np.hypot(dx, dy)
            g_now = antenna_gain_db(cell, dx, dy, self.h_ue)
            g = g_now
            if self.steer_f > 0 and cell.ref_az_deg is not None:
                import copy as _c
                ref = _c.copy(cell)
                ref.az_deg, ref.tilt_deg = cell.ref_az_deg, cell.ref_tilt_deg
                g_ref = antenna_gain_db(ref, dx, dy, self.h_ue)
                g = 10 * np.log10(self.steer_f * 10 ** (g_ref / 10) + (1 - self.steer_f) * 10 ** (g_now / 10))
            if self.pl_family == "cost231":
                pl = pl_cost231(d2d, cell.h, self.h_ue, cell.freq_ghz, los)
            else:
                pl = pl_uma(d2d, cell.h, self.h_ue, cell.freq_ghz, los)
            base = cell.p_re_dbm + g - pl
        r = base - np.minimum(self.k_bldg_db * runs, self.max_bldg_db)
        if self.truth:
            i, j = self.scene.to_ij(pts)
            sig = np.where(los, self.sig_los, self.sig_nlos)
            r = r - sig * self.shadow_field(cell.site_id)[i, j] + cell.bias_db
        return r

    def rsrp_matrix(self, net: Network, pts: np.ndarray) -> np.ndarray:
        out = np.full((len(pts), net.n_cells), np.nan)
        for c in net.cells:
            if c.active:
                out[:, c.cell_id] = self.rsrp(c, pts)
        return out


def rsrp_uma_statistical(cell: Cell, pts: np.ndarray, h_ue: float = 1.5) -> np.ndarray:
    """Plain 38.901 UMa with LoS-probability weighting; no geometry. Baseline model."""
    dx, dy = pts[:, 0] - cell.x, pts[:, 1] - cell.y
    d2d = np.hypot(dx, dy)
    pl = (p_los_uma(d2d) * pl_uma(d2d, cell.h, h_ue, cell.freq_ghz, np.ones_like(d2d, bool))
          + (1 - p_los_uma(d2d)) * pl_uma(d2d, cell.h, h_ue, cell.freq_ghz, np.zeros_like(d2d, bool)))
    return cell.p_re_dbm + antenna_gain_db(cell, dx, dy, h_ue) - pl
