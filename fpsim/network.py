"""Cellular network configuration and 3GPP TR 38.901 sector antenna."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Cell:
    cell_id: int
    site_id: int
    x: float
    y: float
    h: float = 30.0            # antenna height (m)
    az_deg: float = 0.0        # boresight azimuth, 0 = +x axis, counter-clockwise
    tilt_deg: float = 6.0      # electrical + mechanical downtilt (deg, positive down)
    p_re_dbm: float = 15.2     # power per resource element (46 dBm over 100 PRB)
    freq_ghz: float = 1.8
    bias_db: float = 0.0       # unmodelled per-cell offset (cable loss, pattern error) - TRUE world only
    active: bool = True
    ref_az_deg: float | None = None    # as-planned azimuth/tilt; used only by the stress-test truth
    ref_tilt_deg: float | None = None  # (a power share that does not follow antenna steering)


@dataclass
class Network:
    cells: list = field(default_factory=list)

    def copy(self) -> "Network":
        return copy.deepcopy(self)

    @property
    def n_cells(self) -> int:
        return len(self.cells)

    def active_ids(self) -> list:
        return [c.cell_id for c in self.cells if c.active]

    def by_id(self, cid: int) -> Cell:
        return self.cells[cid]

    def site_cells(self, site_id: int) -> list:
        return [c for c in self.cells if c.site_id == site_id]


def antenna_gain_db(cell: Cell, dx: np.ndarray, dy: np.ndarray, h_ue: float = 1.5,
                    hpbw_h: float = 65.0, hpbw_v: float = 10.0, a_max: float = 30.0,
                    sla_v: float = 20.0, g_max: float = 15.0) -> np.ndarray:
    """TR 38.901 Table 7.3-1 style sector pattern (single element, no array factor)."""
    phi = np.degrees(np.arctan2(dy, dx)) - cell.az_deg
    phi = (phi + 180.0) % 360.0 - 180.0
    d2 = np.hypot(dx, dy) + 1e-6
    elev_down = np.degrees(np.arctan2(cell.h - h_ue, d2))
    a_h = -np.minimum(12.0 * (phi / hpbw_h) ** 2, a_max)
    a_v = -np.minimum(12.0 * ((elev_down - cell.tilt_deg) / hpbw_v) ** 2, sla_v)
    return g_max - np.minimum(-(a_h + a_v), a_max)


def hex_network(scene_size: tuple, isd_m: float = 500.0, margin_m: float = 150.0,
                seed: int = 0, jitter_m: float = 40.0, h_mean: float = 30.0,
                bias_sigma_db: float = 2.0) -> Network:
    """Three-sector sites on a jittered hexagonal layout inside the scene."""
    rng = np.random.default_rng(seed)
    W, H = scene_size
    dy = isd_m * np.sqrt(3) / 2
    cells, sid = [], 0
    row, y = 0, margin_m
    while y <= H - margin_m:
        x = margin_m + (isd_m / 2 if row % 2 else 0.0)
        while x <= W - margin_m:
            sx, sy = x + rng.normal(0, jitter_m), y + rng.normal(0, jitter_m)
            h = h_mean + rng.normal(0, 4)
            az0 = rng.uniform(0, 120)
            for s in range(3):
                az, tl = (az0 + 120 * s) % 360, 6.0 + rng.normal(0, 1.0)
                cells.append(Cell(len(cells), sid, sx, sy, h, az, tl,
                                  bias_db=rng.normal(0, bias_sigma_db), ref_az_deg=az, ref_tilt_deg=tl))
            sid += 1
            x += isd_m
        y += dy
        row += 1
    return Network(cells)
