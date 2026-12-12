"""City geometry as a building-height raster.

All geometry here is SYNTHETIC unless loaded from a real city model
(e.g. the Vienna BKM GeoTIFF via fpsim.vienna).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Scene:
    heights: np.ndarray          # [ny, nx] building height in m, 0 = open/street
    res_m: float = 10.0          # raster resolution
    origin: tuple = (0.0, 0.0)   # (x0, y0) of raster corner, metres

    @property
    def ny(self) -> int:
        return self.heights.shape[0]

    @property
    def nx(self) -> int:
        return self.heights.shape[1]

    @property
    def size_xy(self) -> tuple:
        return self.nx * self.res_m, self.ny * self.res_m

    def copy(self) -> "Scene":
        return Scene(self.heights.copy(), self.res_m, self.origin)

    def to_ij(self, pts: np.ndarray) -> tuple:
        """Metric (x, y) -> raster (row i, col j), clipped to the raster."""
        j = np.floor((pts[..., 0] - self.origin[0]) / self.res_m).astype(int)
        i = np.floor((pts[..., 1] - self.origin[1]) / self.res_m).astype(int)
        return np.clip(i, 0, self.ny - 1), np.clip(j, 0, self.nx - 1)

    def height_at(self, pts: np.ndarray) -> np.ndarray:
        i, j = self.to_ij(pts)
        return self.heights[i, j]

    def grid_points(self, outdoor_only: bool = True) -> np.ndarray:
        """Centres of raster pixels as (N, 2) metric coordinates."""
        jj, ii = np.meshgrid(np.arange(self.nx), np.arange(self.ny))
        x = self.origin[0] + (jj + 0.5) * self.res_m
        y = self.origin[1] + (ii + 0.5) * self.res_m
        pts = np.stack([x.ravel(), y.ravel()], axis=1)
        if outdoor_only:
            pts = pts[self.heights.ravel() == 0]
        return pts

    def add_building(self, x0: float, y0: float, w: float, d: float, h: float) -> np.ndarray:
        """Insert a box building; returns boolean raster mask of changed pixels."""
        j0 = int((x0 - self.origin[0]) / self.res_m)
        i0 = int((y0 - self.origin[1]) / self.res_m)
        j1 = int(np.ceil((x0 + w - self.origin[0]) / self.res_m))
        i1 = int(np.ceil((y0 + d - self.origin[1]) / self.res_m))
        mask = np.zeros_like(self.heights, dtype=bool)
        mask[max(i0, 0):min(i1, self.ny), max(j0, 0):min(j1, self.nx)] = True
        self.heights[mask] = h
        return mask


def synthetic_city(size_m: float = 1500.0, res_m: float = 10.0, block_m: float = 90.0,
                   street_m: float = 20.0, park_frac: float = 0.08, h_median: float = 22.0,
                   h_sigma: float = 0.35, seed: int = 0) -> Scene:
    """Manhattan-style synthetic city: rectangular blocks, streets, a few open plazas.

    Each block holds 1 to 4 buildings with log-normal heights.
    """
    rng = np.random.default_rng(seed)
    n = int(round(size_m / res_m))
    H = np.zeros((n, n))
    pitch = block_m + street_m
    nb = int(np.ceil(size_m / pitch))
    for bi in range(nb):
        for bj in range(nb):
            if rng.random() < park_frac:
                continue  # open plaza / park
            y0, x0 = bi * pitch + street_m / 2, bj * pitch + street_m / 2
            # split block into 1..4 sub-buildings with small courtyards
            nsx, nsy = rng.integers(1, 3), rng.integers(1, 3)
            sw, sd = block_m / nsx, block_m / nsy
            for a in range(nsx):
                for b in range(nsy):
                    if rng.random() < 0.1:
                        continue
                    h = h_median * np.exp(h_sigma * rng.standard_normal())
                    xs, ys = x0 + a * sw, y0 + b * sd
                    j0, j1 = int(xs / res_m), int((xs + sw - res_m) / res_m)
                    i0, i1 = int(ys / res_m), int((ys + sd - res_m) / res_m)
                    H[max(i0, 0):min(i1 + 1, n), max(j0, 0):min(j1 + 1, n)] = h
    return Scene(H, res_m)
