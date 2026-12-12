"""Vienna 4G/5G Drive-Test Dataset (Zenodo 10.5281/zenodo.18322065, CC BY 4.0) - REAL DATA.

E1-real: emulated site addition.  One real eNB is hidden from the fingerprint DB (as if it
were not yet deployed); its cells are then restored from UNLABELLED real scanner snapshots.
Test snapshots keep their GPS label for evaluation only.

Known limits (state them in the paper): raw GPS (~4 m RMSE per the dataset paper), estimated
cell positions / azimuths / heights (not operator ground truth), scanner rather than UE
reports (queries are cut to the 8 strongest cells to mimic UE measurement reports).
`e1_real` uses a TR 38.901 UMa prior with a global offset; `e1_real_twin` uses the Vienna
building model (BKM) in a geometric twin.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import update as U
from .fingerprint import FingerprintDB, errors, summary
from .measurements import Meas
from .network import Cell
from .propagation import rsrp_uma_statistical


BKM_ORIGIN = (612009.0, 496151.0)   # EPSG:31287 top-left corner of the BKM raster, 1 m pixels


def load_lte_scanner(root: str, operator: str = "A") -> tuple:
    """Scanner LTE detections + estimated cell info, projected to EPSG:31287 (metres)."""
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:4326", "EPSG:31287", always_xy=True)
    d = pd.read_parquet(os.path.join(root, "scanner", "scanner_data_lte.parquet"))
    ci = pd.read_parquet(os.path.join(root, "estimated_cell_info", "cell_info_final_lte.parquet"))
    d = d[d.operator == operator].copy()
    ci = ci[ci.operator == operator].copy()
    # operators B and C list some cells twice (identical rows); one row per cell, otherwise
    # the merge in build_matrix duplicates cells and shifts column geometry (found in v4)
    ci = ci.drop_duplicates("cell_id", keep="first")
    d["x"], d["y"] = tr.transform(d.longitude.values, d.latitude.values)
    ci["x"], ci["y"] = tr.transform(ci.longitude.values, ci.latitude.values)
    # The source azimuth is clockwise from geographic north; the simulator uses the grid
    # angle counter-clockwise from +x (east).  Convert by projecting a 100 m geodesic along
    # the source bearing into EPSG:31287 (this also absorbs the grid convergence).
    ci["azimuth_src_deg"] = ci.azimuth_deg
    ci["azimuth_deg"] = source_bearing_to_grid(ci.longitude.values, ci.latitude.values,
                                               ci.azimuth_deg.values)   # grid angle, CCW from +x
    return d, ci


def source_bearing_to_grid(lon, lat, az_cw_north):
    """Clockwise-from-geographic-north bearing -> EPSG:31287 grid angle counter-clockwise from
    +x (east), via a 100 m geodesic projected into the grid (absorbs grid convergence)."""
    from pyproj import Geod, Transformer
    tr = Transformer.from_crs("EPSG:4326", "EPSG:31287", always_xy=True)
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    az = np.asarray(az_cw_north, float).copy()
    ok = np.isfinite(az) & np.isfinite(lon) & np.isfinite(lat)
    out = np.full(len(az), np.nan)
    if ok.any():
        lon2, lat2, _ = Geod(ellps="WGS84").fwd(lon[ok], lat[ok], az[ok], np.full(ok.sum(), 100.0))
        x1, y1 = tr.transform(lon[ok], lat[ok])
        x2, y2 = tr.transform(lon2, lat2)
        out[ok] = np.degrees(np.arctan2(np.asarray(y2) - y1, np.asarray(x2) - x1)) % 360
    return out


def load_bkm_scene(bkm_tif: str, x0: float, y0: float, size: float, res_m: float = 5.0):
    """Crop the Vienna building model (Baukoerpermodell, Stadtvermessung Wien, CC BY 4.0) to
    [x0, x0+size] x [y0, y0+size] (EPSG:31287) and resample to res_m.  A pixel is a building
    if >= 50 % of its 1 m sub-pixels are; its height is their mean.  Terrain is ignored.
    Returns a Scene in LOCAL coordinates (origin at x0, y0; rows increase northwards)."""
    import tifffile
    import zarr
    from .scene import Scene
    z = zarr.open(tifffile.TiffFile(bkm_tif).pages[0].aszarr(), mode="r")
    c0 = int(round(x0 - BKM_ORIGIN[0]))
    r1 = int(round(BKM_ORIGIN[1] - y0))          # southern edge row
    n = int(round(size))
    a = np.asarray(z[r1 - n:r1, c0:c0 + n], dtype=np.float32)[::-1]   # flip: row 0 = south
    a = np.nan_to_num(a)
    k = int(res_m)
    m = n // k
    blk = a[:m * k, :m * k].reshape(m, k, m, k)
    occ = (blk > 0).mean(axis=(1, 3))
    with np.errstate(invalid="ignore"):
        h = np.where(blk > 0, blk, np.nan)
        hm = np.nan_to_num(np.nanmean(h, axis=(1, 3)))
    return Scene(np.where(occ >= 0.5, hm, 0.0), res_m)


def densest_region(d: pd.DataFrame, size_m: float = 2000.0) -> tuple:
    g = d.groupby("measurement_id")[["x", "y"]].first()
    H, xe, ye = np.histogram2d(g.x, g.y, bins=[np.arange(g.x.min(), g.x.max() + 250, 250),
                                                 np.arange(g.y.min(), g.y.max() + 250, 250)])
    k = int(size_m / 250)
    best, arg = -1, (0, 0)
    for i in range(H.shape[0] - k):
        for j in range(H.shape[1] - k):
            s = H[i:i + k, j:j + k].sum()
            if s > best:
                best, arg = s, (i, j)
    return xe[arg[0]], ye[arg[1]], size_m


@dataclass
class RealSetup:
    snaps: pd.DataFrame        # one row per snapshot: x, y, day
    R: np.ndarray              # [S, C] RSRP matrix (NaN = not detected)
    cells: pd.DataFrame        # column index -> cell_id, enb_id, channel, est. geometry
    res_m: float


def build_matrix(d, ci, x0, y0, size, res_m=20.0, min_det=50, band_mhz=None,
                 window_s: float = 2.0, vocab_days=None, extra_cells=None) -> RealSetup:
    """vocab_days: if given, the cell vocabulary (>= min_det detections) is counted on those
    days only (historical data), so held-out days cannot influence feature selection."""
    r = d[(d.x >= x0) & (d.x < x0 + size) & (d.y >= y0) & (d.y < y0 + size)].copy()
    if band_mhz is not None:
        r = r[(r.frequency_khz / 1000).round().isin(band_mhz)]
    if vocab_days is not None:
        day = pd.to_datetime(r.time).dt.normalize().values.astype("datetime64[ns]")
        cnt = r[np.isin(day, np.asarray(vocab_days, dtype="datetime64[ns]"))].cell_id.value_counts()
    else:
        cnt = r.cell_id.value_counts()
    keep = cnt[cnt >= min_det].index
    if extra_cells is not None:       # cells announced by configuration (e.g. a new eNB)
        keep = keep.union(pd.Index([c for c in extra_cells if c in set(r.cell_id)]))
    r = r[r.cell_id.isin(keep)]
    cols = pd.Index(sorted(keep))
    # one fingerprint = all carriers scanned within the same `window_s` (scanner snapshots are
    # per channel); multiple detections of a cell in the window are averaged
    r["snap"] = (pd.to_datetime(r.time).astype("int64") // int(window_s * 1e9))
    r = r.groupby(["snap", "cell_id"], as_index=False).agg(
        x=("x", "mean"), y=("y", "mean"), time=("time", "first"), rsrp_dbm=("rsrp_dbm", "mean"),
        enb_id=("enb_id", "first"), frequency_khz=("frequency_khz", "first"))
    snaps = r.groupby("snap").agg(x=("x", "mean"), y=("y", "mean"), time=("time", "first"))
    R = np.full((len(snaps), len(cols)), np.nan)
    si = snaps.index.get_indexer(r.snap)
    cj = cols.get_indexer(r.cell_id)
    R[si, cj] = r.rsrp_dbm.values
    meta = r.groupby("cell_id").agg(enb_id=("enb_id", "first"), freq_khz=("frequency_khz", "first"))
    meta = meta.loc[cols]
    meta.index.name = "cell_id"
    meta = meta.reset_index()
    meta = meta.merge(ci[["cell_id", "x", "y", "height_m", "azimuth_deg"]], on="cell_id", how="left")
    snaps = snaps.reset_index()
    snaps["x"] -= x0
    snaps["y"] -= y0
    meta["x"] -= x0
    meta["y"] -= y0
    return RealSetup(snaps, R, meta, res_m)


def grid_db(pts, R, res_m, idx) -> FingerprintDB:
    """Average labelled snapshots per grid pixel (DB grid on the (k+0.5)*res lattice)."""
    key = np.floor(pts[idx] / res_m).astype(int)
    uk, inv = np.unique(key, axis=0, return_inverse=True)
    F = np.full((len(uk), R.shape[1]), np.nan)
    with np.errstate(invalid="ignore"):
        for c in range(R.shape[1]):
            v = R[idx, c]
            s = np.bincount(inv, np.nan_to_num(v), len(uk))
            n = np.bincount(inv, np.isfinite(v).astype(float), len(uk))
            F[:, c] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    return FingerprintDB((uk + 0.5) * res_m, F)


def block_split(setup: "RealSetup", rng, fracs=(0.55, 0.30), block_s: float = 120.0):
    """Split snapshots into DB / unlabelled / test by whole drive blocks of `block_s` seconds,
    so that no test snapshot has a same-drive neighbour seconds away in another split."""
    blk = (pd.to_datetime(setup.snaps.time.values).astype("int64") // int(block_s * 1e9)).values
    ub = rng.permutation(np.unique(blk))
    n1, n2 = int(fracs[0] * len(ub)), int((fracs[0] + fracs[1]) * len(ub))
    a, b = set(ub[:n1]), set(ub[n1:n2])
    lab = np.array([0 if x in a else (1 if x in b else 2) for x in blk])
    return np.where(lab == 0)[0], np.where(lab == 1)[0], np.where(lab == 2)[0]


def top_n(R, n=8):
    out = R.copy()
    filled = np.where(np.isnan(out), -np.inf, out)
    drop = np.argsort(-filled, axis=1)[:, n:]
    np.put_along_axis(out, drop, np.nan, axis=1)
    return out


class StatTwin:
    """UMa prior from ESTIMATED cell geometry + one global offset (no building model)."""

    def __init__(self, cells: pd.DataFrame, tilt_deg=6.0, p_re_dbm=15.2):
        self.cells, self.offset, self.view = cells, 0.0, None
        self._cell = {}
        for k, r in cells.iterrows():
            if np.isfinite(r.x):
                self._cell[k] = Cell(k, int(r.enb_id), r.x, r.y,
                                     float(r.height_m) if np.isfinite(r.height_m) else 25.0,
                                     float(r.azimuth_deg) if np.isfinite(r.azimuth_deg) else 0.0,
                                     tilt_deg, p_re_dbm, float(r.freq_khz) / 1e6)

    def has(self, cid):
        return cid in self._cell

    def predict(self, cid, pts):
        return rsrp_uma_statistical(self._cell[cid], pts) + self.offset

    def calibrate(self, db: FingerprintDB, cids):
        res = []
        for c in cids:
            if not self.has(c):
                continue
            col = db.F[:, c]
            ok = np.isfinite(col) & (col > -115)
            res.append(col[ok] - (self.predict(c, db.pts[ok]) - self.offset))
        res = np.concatenate(res)
        self.offset = float(np.median(res))
        return {"offset_db": self.offset, "rmse_db": float(np.sqrt(np.mean((res - self.offset) ** 2)))}


def e1_real(setup: RealSetup, enb: int, rng, frac_db=0.55, frac_unlab=0.30, n_report=8,
            gp=None) -> tuple:
    gp = gp or {"ls": 60.0, "sig_f": 5.0, "sig_n": 6.0}
    i_db, i_un, i_te = block_split(setup, rng, (frac_db, frac_unlab))
    pts = setup.snaps[["x", "y"]].values
    new = list(np.where(setup.cells.enb_id.values == enb)[0])
    db_full = grid_db(pts, setup.R, setup.res_m, i_db)          # oracle: all cells labelled
    R_hidden = setup.R.copy()
    R_hidden[:, new] = np.nan
    db_old = grid_db(pts, R_hidden, setup.res_m, i_db)          # before: eNB not deployed

    tw = StatTwin(setup.cells)
    cal = tw.calibrate(db_old, [c for c in range(setup.R.shape[1]) if c not in new])
    new_ok = [c for c in new if tw.has(c)]
    aff = U.affected_area(tw, tw, db_old.pts, new_ok, new_ok, best_old=U.best_server(db_old))
    # test: snapshots whose position falls in the affected area, UE-like top-8 reports
    te_key = db_old.nearest(pts[i_te], setup.res_m)
    i_te = i_te[aff[te_key]]
    test = Meas(top_n(setup.R[i_te], n_report), True, pts[i_te])
    unlab = Meas(top_n(setup.R[i_un], n_report), False, pts[i_un])
    ctx = U.UpdateContext(setup.res_m, db_old, tw, tw, new_ok, new_ok, aff, unlab)
    resurvey_db = db_old.copy()
    resurvey_db.F[:, new] = db_full.F[:, new]
    dbs = {"stale": U.stale(ctx), "uma_prior": U.twin(ctx),
           "uma_prior_pseudo": U.twin_pseudo(ctx, **gp), "resurvey": resurvey_db}
    res = {}
    for k, db in dbs.items():
        res[k] = summary(errors(db.locate(test.rsrp), test.pos))
    meta = {"enb": int(enb), "n_new_cells": len(new), "n_with_geometry": len(new_ok),
            "calibration": cal, "n_test": int(len(i_te)), "n_unlab": int(len(i_un)),
            "n_db_pixels": int(len(db_old.pts)), "affected_pixels": int(aff.sum())}
    return res, meta


def network_from_cells(cells: pd.DataFrame, tilt_deg=6.0, p_re_dbm=15.2):
    """Twin's CM view from ESTIMATED cell info.  Column index = cell_id in the twin.
    Cells without an estimate are inactive placeholders."""
    from .network import Network
    out = []
    for k, r in cells.iterrows():
        ok = np.isfinite(r.x)
        out.append(Cell(k, int(r.enb_id), float(r.x) if ok else 0.0, float(r.y) if ok else 0.0,
                        float(r.height_m) if ok and np.isfinite(r.height_m) else 25.0,
                        float(r.azimuth_deg) if ok and np.isfinite(r.azimuth_deg) else 0.0,
                        tilt_deg, p_re_dbm, float(r.freq_khz) / 1e6, active=bool(ok)))
    return Network(out)


def e1_real_twin(setup: RealSetup, scene, enb: int, rng, frac_db=0.55, frac_unlab=0.30,
                 n_report=8, gp=None, refine=True, unet=None, nn=False, nn_epochs=40,
                 nn_pretrain=False) -> tuple:
    """E1-real with the Vienna building model in the twin."""
    from .twin import DigitalTwin
    gp = gp or {"ls": 60.0, "sig_f": 5.0, "sig_n": 6.0}
    i_db, i_un, i_te = block_split(setup, rng, (frac_db, frac_unlab))
    pts = setup.snaps[["x", "y"]].values
    new = list(np.where(setup.cells.enb_id.values == enb)[0])
    db_full = grid_db(pts, setup.R, setup.res_m, i_db)
    R_hidden = setup.R.copy()
    R_hidden[:, new] = np.nan
    db_old = grid_db(pts, R_hidden, setup.res_m, i_db)

    view = network_from_cells(setup.cells)
    tw = DigitalTwin(scene, view, k_bldg_db=1.0)
    calib = [c.cell_id for c in view.cells if c.active and c.cell_id not in new]
    moves = tw.refine_sites(db_old, calib, max_pts=400) if refine else {}
    cal = tw.calibrate(db_old, calib, rng=rng)
    # new cells: offset = median calibrated offset of cells on the same carrier frequency
    freq = setup.cells.freq_khz.values
    for c in new:
        same = [tw.c[k] for k in calib if k in tw.c and freq[k] == freq[c]]
        tw.c[c] = float(np.median(same)) if same else 0.0
    new_ok = [c for c in new if view.cells[c].active]
    aff = U.affected_area(tw, tw, db_old.pts, new_ok, new_ok, best_old=U.best_server(db_old))
    te_key = db_old.nearest(pts[i_te], setup.res_m)
    i_te = i_te[aff[te_key]]
    test = Meas(top_n(setup.R[i_te], n_report), True, pts[i_te])
    unlab = Meas(top_n(setup.R[i_un], n_report), False, pts[i_un])
    ctx = U.UpdateContext(setup.res_m, db_old, tw, tw, new_ok, new_ok, aff, unlab)
    resurvey_db = db_old.copy()
    resurvey_db.F[:, new] = db_full.F[:, new]
    stw = StatTwin(setup.cells)
    stw.calibrate(db_old, calib)
    ctx_u = U.UpdateContext(setup.res_m, db_old, stw, stw, new_ok, new_ok, aff, unlab)
    dbs = {"stale": U.stale(ctx), "uma_prior_pseudo": U.twin_pseudo(ctx_u, **gp),
           "bkm_twin": U.twin(ctx), "bkm_twin_pseudo": U.twin_pseudo(ctx, **gp),
           "resurvey": resurvey_db}
    if unet is not None:   # U-Net pretrained on SIMULATED cities only (sim-to-real transfer)
        dbs["bkm_twin_pseudo_unet"] = U.twin_pseudo(ctx, unet=unet, **gp)
    res = {k: summary(errors(db.locate(test.rsrp), test.pos)) for k, db in dbs.items()}
    if nn:
        from .ai import PositioningModel
        size = float(max(setup.snaps.x.max(), setup.snaps.y.max())) + 5.0
        base = PositioningModel(setup.R.shape[1], (size, size), seed=int(rng.integers(1 << 30)))
        base.train_db(db_old, epochs=nn_epochs, res_m=setup.res_m)
        regen = dbs["bkm_twin"]
        models = {"nn_stale": base}
        for key, name in [("bkm_twin", "nn_ft_regen"), ("resurvey", "nn_ft_resurvey")]:
            m = base.copy()
            m.finetune(dbs[key], res_m=setup.res_m)
            models[name] = m
        est, spread = regen.locate(unlab.rsrp, return_spread=True)
        conf = spread <= np.nanquantile(spread, 0.5)
        m = base.copy()
        m.finetune(regen, reports=(unlab.rsrp[conf], est[conf]), res_m=setup.res_m)
        models["nn_ft_regen_reports"] = m
        if nn_pretrain:
            # dense twin-predicted fingerprints of the OLD cells on a 20 m outdoor lattice,
            # then fine-tuning on the real (road-only) DB
            u = np.arange(setup.res_m / 2, size, setup.res_m)
            X, Y = np.meshgrid(u, u)
            lat = np.stack([X.ravel(), Y.ravel()], 1)
            lat = lat[scene.height_at(lat) == 0]
            Fd = np.full((len(lat), setup.R.shape[1]), np.nan)
            for c in calib:
                v = tw.predict(c, lat)
                Fd[:, c] = np.where(v > -124, v, np.nan)
            pt = PositioningModel(setup.R.shape[1], (size, size), seed=int(rng.integers(1 << 30)))
            pt.train_db(FingerprintDB(lat, Fd), epochs=30, res_m=setup.res_m)
            pt.finetune(db_old, epochs=15, res_m=setup.res_m)
            models["nnpt_stale"] = pt
            for key, name in [("bkm_twin", "nnpt_ft_regen"), ("resurvey", "nnpt_ft_resurvey")]:
                m = pt.copy()
                m.finetune(dbs[key], res_m=setup.res_m)
                models[name] = m
        for k, mdl in models.items():
            q = test.rsrp if not k.endswith("_stale") else np.where(db_old.known_cols[None, :], test.rsrp, np.nan)
            res[k] = summary(errors(mdl.predict(q), test.pos))
    # twin accuracy on the hidden cells, against labelled DB pixels (evaluation only)
    acc = []
    for c in new_ok:
        col = db_full.F[:, c]
        ok = np.isfinite(col) & (col > -115)
        if ok.sum():
            acc.append(np.sqrt(np.mean((tw.predict(c, db_full.pts[ok]) - col[ok]) ** 2)))
    meta = {"enb": int(enb), "n_new_cells": len(new), "n_with_geometry": len(new_ok),
            "calibration": {k: v for k, v in cal.items()}, "n_sites_refined": len(moves),
            "median_site_move_m": float(np.median([np.hypot(*m) for m in moves.values()])) if moves else 0.0,
            "hidden_cell_rmse_db": float(np.mean(acc)) if acc else None,
            "n_test": int(len(i_te)), "affected_pixels": int(aff.sum())}
    return res, meta


# --------------------------------------------------------------------------------------------
# E2-real: a REAL site addition observed between drive days (no emulation)
# --------------------------------------------------------------------------------------------
class BlindSiteTwin:
    """Prior for new cells whose geometry is NOT in any CM record available to us: an
    omnidirectional TR 38.901 UMa shape around a site position estimated blindly from
    unlabelled reports.  The absolute level is left to the GP mean (median residual)."""

    def __init__(self, site_xy, h=25.0, fc_ghz=1.8):
        self.xy, self.h, self.fc = np.asarray(site_xy, float), h, fc_ghz
        self.view = None

    def predict(self, cid, pts):
        from .propagation import p_los_uma, pl_uma
        d = np.hypot(pts[:, 0] - self.xy[0], pts[:, 1] - self.xy[1])
        pl = (p_los_uma(d) * pl_uma(d, self.h, 1.5, self.fc, np.ones_like(d, bool))
              + (1 - p_los_uma(d)) * pl_uma(d, self.h, 1.5, self.fc, np.zeros_like(d, bool)))
        return 40.0 - pl            # arbitrary level; the GP mean absorbs the offset


def blind_site_estimate(db_old: FingerprintDB, rsrp, new_cols, top_frac=0.1):
    """Site position = median pseudo-position of the reports in which a new cell is strongest
    (top `top_frac` by RSRP), pseudo-positions from the OLD DB (old cells only)."""
    keep = np.ones(rsrp.shape[1], bool)
    keep[new_cols] = False
    est = db_old.locate(rsrp, cols=keep)
    best_new = np.nanmax(np.where(np.isfinite(rsrp[:, new_cols]), rsrp[:, new_cols], -200), 1)
    # v5 (audit V05): rank only among reports that hear a new cell AND can be located
    has = (best_new > -200) & np.isfinite(est).all(1)
    if not has.any():
        return np.array([np.nan, np.nan]), 0
    thr = np.quantile(best_new[has], 1 - top_frac)
    sel = has & (best_new >= thr)
    return np.median(est[sel], axis=0), int(sel.sum())


def e2_real_new_site(root: str, enb: int, operator: str = "C", cut: str = "2025-02-08",
                     size: float = 2000.0, res_m: float = 20.0, seeds=(0, 1, 2), n_report=8,
                     gp=None, max_db_dist_m: float = 40.0, min_det: int = 10):
    """DB from all drive days before `cut`; the eNB first appears on `cut`.  Reports on `cut`
    are split into UNLABELLED (positions hidden) and TEST halves per seed."""
    gp = gp or {"ls": 60.0, "sig_f": 5.0, "sig_n": 6.0}
    d, ci = load_lte_scanner(root, operator)
    g = d[(d.enb_id == enb) & (d.rsrp_dbm > -95)]
    cx, cy = g.x.median(), g.y.median()
    x0, y0 = cx - size / 2, cy - size / 2
    st = build_matrix(d, ci, x0, y0, size, res_m=res_m, min_det=min_det)
    day = pd.to_datetime(st.snaps.time).dt.normalize()
    before = np.where(day < pd.Timestamp(cut))[0]
    after = np.where(day == pd.Timestamp(cut))[0]
    pts = st.snaps[["x", "y"]].values
    new = list(np.where(st.cells.enb_id.values == enb)[0])
    if len(st.R) and len(new) and np.isfinite(st.R[before][:, new]).sum() > 0:
        raise ValueError(f"eNB {enb} has cells detected before {cut}: not a new site")
    db_old = grid_db(pts, st.R, res_m, before)
    # test only where the old DB has coverage (same roads)
    dist = np.min(np.hypot(*(pts[after, None, :] - db_old.pts[None, :, :]).transpose(2, 0, 1)), 1)
    after = after[dist <= max_db_dist_m]
    rows, true_site = [], (cx - x0, cy - y0)
    for s in seeds:
        rng = np.random.default_rng(s)
        # split by 2-minute drive blocks: no test report has a same-drive neighbour seconds
        # away in the unlabelled/labelled half (avoids temporal-adjacency leakage)
        blk = (pd.to_datetime(st.snaps.time.values[after]).astype("int64") // int(120e9)).values
        ub = np.unique(blk)
        un_blocks = rng.permutation(ub)[: len(ub) // 2]
        m_un = np.isin(blk, un_blocks)
        i_un, i_te = after[m_un], after[~m_un]
        unlab = Meas(top_n(st.R[i_un], n_report), False, pts[i_un])
        test = Meas(top_n(st.R[i_te], n_report), True, pts[i_te])
        # labelled re-survey: the unlabelled half WITH its GPS labels, added to the old DB
        rs = grid_db(pts, st.R, res_m, np.concatenate([before, i_un]))
        dbs = {"stale": db_old, "resurvey_same_day_labels": rs}
        site, n_sel = (np.array([np.nan, np.nan]), 0)
        old_cols = [c for c in range(st.R.shape[1]) if c not in new and np.isfinite(db_old.F[:, c]).any()]
        if np.isfinite(unlab.rsrp[:, new]).any():
            site, n_sel = blind_site_estimate(db_old, unlab.rsrp, new)
        if np.isfinite(site).all():
            tw = BlindSiteTwin(site)
            aff = np.hypot(db_old.pts[:, 0] - site[0], db_old.pts[:, 1] - site[1]) < 600
            ctx = U.UpdateContext(res_m, db_old, tw, tw, new, new, aff, unlab)
            dbs["blind_site_prior"] = U.twin(ctx)
            dbs["blind_site_pseudo"], dg = U.twin_pseudo(ctx, return_diag=True, **gp)
        else:
            tw = BlindSiteTwin((size / 2, size / 2))
        # self-refresh: unlabelled GP correction of EVERY old cell (delta 0 prior = old DB)
        # plus the new cells if present, over the whole region
        dbs["self_refresh_pseudo"] = U.self_refresh(db_old, unlab, res_m, cells=old_cols, min_n=8,
                                                    **gp)
        res = {k: summary(errors(db.locate(test.rsrp), test.pos)) for k, db in dbs.items()}
        filled = np.where(np.isfinite(test.rsrp), test.rsrp, -200)
        new_best = np.argmax(filled, 1)
        rows.append({"seed": s, "results": res, "n_unlab": len(i_un), "n_test": len(i_te),
                     "site_err_m": float(np.hypot(site[0] - true_site[0], site[1] - true_site[1])),
                     "n_unlab_with_new": int(np.isfinite(unlab.rsrp[:, new]).any(1).sum()) if new else 0,
                     "n_site_reports": n_sel,
                     "new_best_server_share": float(np.isin(new_best, new).mean())})
    meta = {"enb": enb, "operator": operator, "cut": cut, "n_before": int(len(before)),
            "n_after_on_db_roads": int(len(after)), "n_cells": int(st.R.shape[1]), "n_new": len(new),
            "site_reference": "median of strong (> -95 dBm) detections of the eNB (proxy, not ground truth)"}
    return rows, meta



# --------------------------------------------------------------------------------------------
# E1-real v3 (audit response): chronological design, corrected bearings, no-fix aware scoring
# --------------------------------------------------------------------------------------------
def e1_real_chrono(root: str, bkm_tif: str, operator: str = "A", n_hist_days: int = 9,
                   size: float = 2000.0, res_m: float = 20.0, seeds=(0, 1, 2), n_enb: int = 5,
                   unet=None, nn: bool = True, gp=None, affected_radius_m: float = 600.0,
                   near_db_m: float = 40.0, out_npz_dir: str | None = None, log=print,
                   param: bool = False, tag: str = "E1real3", region=None, min_strong: int = 0,
                   relaxed_geometry: bool = False):
    """Historical days (first n_hist_days) choose the region, vocabulary and hidden eNBs and
    build the DB.  Later days are split BY DATE into unlabelled (positions hidden) and test
    sets, so no test snapshot shares a drive day with the DB or the unlabelled data.
    Scoring (per query, saved): all roads in the region; affected roads = within
    affected_radius_m of the hidden site's CM position (independent of the twin); near-DB
    stratum = within near_db_m of a historical DB pixel.  No-fix queries stay NaN."""
    from .twin import DigitalTwin
    gp = gp or {"ls": 60.0, "sig_f": 5.0, "sig_n": 6.0}
    d, ci = load_lte_scanner(root, operator)
    d["day"] = pd.to_datetime(d.time).dt.normalize()
    days = np.sort(d.day.unique().astype("datetime64[ns]"))
    hist, later = days[:n_hist_days], days[n_hist_days:]
    if region is None:
        x0, y0, size = densest_region(d[d.day.isin(hist)], size)
    else:
        x0, y0 = region
    scene = load_bkm_scene(bkm_tif, x0, y0, size, 5.0)
    st = build_matrix(d, ci, x0, y0, size, res_m=res_m, min_det=50, vocab_days=hist)
    sday = pd.to_datetime(st.snaps.time).dt.normalize().values.astype("datetime64[ns]")
    i_hist = np.where(np.isin(sday, hist))[0]
    assert len(i_hist) > 0, "no historical snapshots in region"
    pts = st.snaps[["x", "y"]].values
    # hidden-eNB candidates ranked on HISTORICAL strong observations only
    cnt = {}
    for e, g in st.cells.groupby("enb_id"):
        if not np.isfinite(g.x).all():
            continue
        inside = ((g.x > 0) & (g.x < size) & (g.y > 0) & (g.y < size)).all() if not relaxed_geometry else \
            (100 < g.x.mean() < size - 100) and (100 < g.y.mean() < size - 100)
        if inside:
            cnt[e] = int((st.R[i_hist][:, g.index] > -95).sum())
    cand = [e for e in sorted(cnt, key=lambda e: -cnt[e]) if cnt[e] >= min_strong][:n_enb]
    later_days = np.array([x for x in later if (sday == x).sum() >= 50])   # days with data in the region
    if len(later_days) < 2:
        return [], {"skipped": "fewer than 2 later days with >= 50 snapshots in the region"}
    rows, seen_splits = [], {}
    for enb in cand:
        new = list(np.where(st.cells.enb_id.values == enb)[0])
        site = st.cells.loc[new, ["x", "y"]].mean().values
        for sd in seeds:
            jf = os.path.join(out_npz_dir, f"{tag}_{enb}_s{sd}.json") if out_npz_dir else None
            perm0 = np.random.default_rng(sd).permutation(len(later_days))
            key = tuple(sorted(str(x)[:10] for x in later_days[perm0[: len(perm0) // 2]]))
            if key in seen_splits.setdefault(enb, set()):        # identical date split: skip
                continue
            seen_splits[enb].add(key)
            if jf and os.path.exists(jf):                 # resumable
                rows.append(json.load(open(jf)))
                continue
            rng = np.random.default_rng(sd)
            perm = rng.permutation(len(later_days))
            un_days, te_days = later_days[perm[: len(perm) // 2]], later_days[perm[len(perm) // 2:]]
            i_un = np.where(np.isin(sday, un_days))[0]
            i_te = np.where(np.isin(sday, te_days))[0]
            R_hidden = st.R.copy()
            R_hidden[:, new] = np.nan
            db_old = grid_db(pts, R_hidden, res_m, i_hist)
            resurvey = grid_db(pts, st.R, res_m, np.concatenate([i_hist, i_un]))  # labelled later data
            net = network_from_cells(st.cells)
            calib = [c.cell_id for c in net.cells if c.active and c.cell_id not in new]
            tw = DigitalTwin(scene, net, k_bldg_db=1.0)
            cal = tw.calibrate(db_old, calib, rng=rng)
            fr = st.cells.freq_khz.values
            for c in new:
                same = [tw.c[k] for k in calib if k in tw.c and fr[k] == fr[c]]
                tw.c[c] = float(np.median(same)) if same else 0.0
            new_ok = [c for c in new if net.cells[c].active]
            aff = U.affected_area(tw, tw, db_old.pts, new_ok, new_ok, best_old=U.best_server(db_old))
            unlab = Meas(top_n(st.R[i_un], 8), False, pts[i_un])
            test = Meas(top_n(st.R[i_te], 8), True, pts[i_te])
            ctx = U.UpdateContext(res_m, db_old, tw, tw, new_ok, new_ok, aff, unlab)
            stw = StatTwin(st.cells)
            stw.calibrate(db_old, calib)
            ctx_u = U.UpdateContext(res_m, db_old, stw, stw, new_ok, new_ok, aff, unlab)
            dbs = {"stale": db_old, "uma_prior": U.twin(ctx_u),
                   "uma_prior_pseudo": U.twin_pseudo(ctx_u, **gp),
                   "bkm_twin": U.twin(ctx), "resurvey": resurvey}
            dbs["bkm_twin_pseudo"], diag = U.twin_pseudo(ctx, return_diag=True, **gp)
            if unet is not None:
                dbs["bkm_twin_pseudo_unet"] = U.twin_pseudo(ctx, unet=unet, **gp)
            if param:                               # v4: 2-parameter correction, pooled prior
                dbs["bkm_twin_param"], dpar = U.twin_pseudo(ctx, corr="param", return_diag=True, **gp)
                dbs["uma_prior_param"] = U.twin_pseudo(ctx_u, corr="param", **gp)
            errs = {k: errors(db.locate(test.rsrp), test.pos) for k, db in dbs.items()}
            if nn:
                from .ai import PositioningModel
                base = PositioningModel(st.R.shape[1], (size, size), seed=int(rng.integers(1 << 30)))
                base.train_db(db_old, epochs=40, res_m=res_m)
                mods = {"nn_stale": base}
                for key, name in [("bkm_twin", "nn_ft_regen"), ("resurvey", "nn_ft_resurvey")]:
                    m = base.copy()
                    m.finetune(dbs[key], res_m=res_m)
                    mods[name] = m
                for k, m in mods.items():
                    errs[k] = errors(m.predict(test.rsrp), test.pos)
            dist_site = np.hypot(test.pos[:, 0] - site[0], test.pos[:, 1] - site[1])
            near = np.min(np.hypot(*(test.pos[:, None, :] - db_old.pts[None, ::1, :]).transpose(2, 0, 1)), 1) \
                if len(db_old.pts) * len(test.pos) < 3e7 else np.full(len(test.pos), np.nan)
            masks = {"all": np.ones(len(test.pos), bool), "affected": dist_site <= affected_radius_m,
                     "near_db": near <= near_db_m}
            n_new_rep = {int(c): int(np.isfinite(unlab.rsrp[:, c]).sum()) for c in new_ok}
            row = {"enb": int(enb), "seed": int(sd), "un_days": [str(x)[:10] for x in un_days],
                   "test_days": [str(x)[:10] for x in te_days], "n_test": int(len(i_te)),
                   "n_unlab": int(len(i_un)), "unlab_reports_per_new_cell": n_new_rep,
                   "calibration": {k: v for k, v in cal.items()}, "diag": diag, "res": {},
                   "operator": operator, "param": dpar.get("param") if param else None}
            for mk, mm in masks.items():
                row["res"][mk] = {k: summary(e[mm]) for k, e in errs.items()} if mm.any() else {}
            rows.append(row)
            if jf:
                json.dump(row, open(jf, "w"), default=float)
            if out_npz_dir:
                np.savez_compressed(os.path.join(out_npz_dir, f"{tag}_{enb}_s{sd}.npz"),
                                    **{f"err_{k}": v for k, v in errs.items()},
                                    **{f"mask_{k}": v for k, v in masks.items()})
            log(f"{enb} s{sd} n_test={len(i_te)} " + " ".join(
                f"{k}={row['res']['affected'].get(k, {}).get('p50', float('nan')):.1f}"
                for k in ["stale", "bkm_twin", "uma_prior_pseudo", "resurvey", "nn_ft_regen"]))
    meta = {"hist_days": [str(x)[:10] for x in hist], "later_days": [str(x)[:10] for x in later],
            "region_origin": [float(x0), float(y0)], "candidates": [int(c) for c in cand],
            "later_days_with_data": [str(x)[:10] for x in later_days],
            "n_cells": int(st.R.shape[1])}
    return rows, meta


# --------------------------------------------------------------------------------------------
# E2-real v3 (audit response F07/F08/F09): newly observed eNB
# --------------------------------------------------------------------------------------------
def e2_real_v3(root: str, enb: int, operator: str = "C", cut: str = "2025-02-08",
               size: float = 2000.0, res_m: float = 20.0, seeds=range(5), n_report=8,
               gp=None, near_db_m: float = 40.0, min_det: int = 10, out_npz_dir=None,
               tag: str = "E2real3"):
    """The eNB is first OBSERVED in the drive data on `cut` (commissioning is not proven).
    DB = all days before `cut`. Reports on `cut` are split by 2-min drive blocks into an
    UNLABELLED half and a TEST half. The unlabelled half is NOT filtered by true position
    (only observable data are used by the methods); the test half is scored on all roads and
    on the subset within `near_db_m` of an old-DB pixel (evaluation scope only).
    Refresh decomposition: old cells only / new cells only / both."""
    gp = gp or {"ls": 60.0, "sig_f": 5.0, "sig_n": 6.0}
    d, ci = load_lte_scanner(root, operator)
    g = d[(d.enb_id == enb) & (d.rsrp_dbm > -95)]
    cx, cy = g.x.median(), g.y.median()
    x0, y0 = cx - size / 2, cy - size / 2
    st = build_matrix(d, ci, x0, y0, size, res_m=res_m, min_det=min_det)
    day = pd.to_datetime(st.snaps.time).dt.normalize()
    before = np.where(day < pd.Timestamp(cut))[0]
    after = np.where(day == pd.Timestamp(cut))[0]
    pts = st.snaps[["x", "y"]].values
    new = list(np.where(st.cells.enb_id.values == enb)[0])
    if len(new) and np.isfinite(st.R[before][:, new]).sum() > 0:
        raise ValueError(f"eNB {enb} observed before {cut}")
    db_old = grid_db(pts, st.R, res_m, before)
    old_cols = [c for c in range(st.R.shape[1]) if c not in new and np.isfinite(db_old.F[:, c]).any()]
    rows, true_site = [], (cx - x0, cy - y0)
    for s in seeds:
        rng = np.random.default_rng(s)
        blk = (pd.to_datetime(st.snaps.time.values[after]).astype("int64") // int(120e9)).values
        ub = np.unique(blk)
        m_un = np.isin(blk, rng.permutation(ub)[: len(ub) // 2])
        i_un, i_te = after[m_un], after[~m_un]
        unlab = Meas(top_n(st.R[i_un], n_report), False, pts[i_un])
        test = Meas(top_n(st.R[i_te], n_report), True, pts[i_te])
        dist = np.min(np.hypot(*(test.pos[:, None, :] - db_old.pts[None, :, :]).transpose(2, 0, 1)), 1)
        near = dist <= near_db_m
        dbs = {"stale": db_old,
               "resurvey_same_day_labels": grid_db(pts, st.R, res_m, np.concatenate([before, i_un]))}
        site, n_sel, fit_n = np.array([np.nan, np.nan]), 0, {}
        dbs["refresh_old_only"] = U.self_refresh(db_old, unlab, res_m, cells=old_cols, min_n=8, **gp)
        if np.isfinite(unlab.rsrp[:, new]).any():
            site, n_sel = blind_site_estimate(db_old, unlab.rsrp, new)
        if np.isfinite(site).all():
            tw = BlindSiteTwin(site)
            aff = np.hypot(db_old.pts[:, 0] - site[0], db_old.pts[:, 1] - site[1]) < 600
            ctx = U.UpdateContext(res_m, db_old, tw, tw, new, new, aff, unlab)
            dbs["new_only_prior"] = U.twin(ctx)
            dbs["new_only_pseudo"], dg = U.twin_pseudo(ctx, return_diag=True, **gp)
            dbs["new_only_param"] = U.twin_pseudo(ctx, corr="param", **gp)
            fit_n = {str(st.cells.cell_id.values[k]) if "cell_id" in st.cells else str(k): v
                     for k, v in dg.get("fit_n", {}).items()}
            dbs["both"] = U.self_refresh(dbs["new_only_pseudo"], unlab, res_m, cells=old_cols,
                                         min_n=8, **gp)
        err = {k: errors(db.locate(test.rsrp), test.pos) for k, db in dbs.items()}
        if out_npz_dir:
            os.makedirs(out_npz_dir, exist_ok=True)
            np.savez_compressed(os.path.join(out_npz_dir, f"{tag}_{enb}_s{s}.npz"),
                                near_db=near, **{f"err_{k}": v for k, v in err.items()})
        res = {area: {k: summary(e[m]) for k, e in err.items()}
               for area, m in (("all", np.ones(len(near), bool)), ("near_db", near))}
        filled = np.where(np.isfinite(test.rsrp), test.rsrp, -200)
        rows.append({"seed": s, "results": res, "n_unlab": int(len(i_un)), "n_test": int(len(i_te)),
                     "n_test_near_db": int(near.sum()),
                     "site_err_m": float(np.hypot(site[0] - true_site[0], site[1] - true_site[1])),
                     "n_unlab_with_new": int(np.isfinite(unlab.rsrp[:, new]).any(1).sum()) if new else 0,
                     "fit_n_per_new_cell": fit_n, "n_site_reports": int(n_sel),
                     "new_best_server_share_test": float(np.isin(np.argmax(filled, 1), new).mean())})
    meta = {"enb": enb, "label": "newly observed eNB (first detected on cut date; commissioning not proven)",
            "operator": operator, "cut": cut, "n_before": int(len(before)), "n_after": int(len(after)),
            "n_cells": int(st.R.shape[1]), "n_new": len(new),
            "site_reference": "median of strong (> -95 dBm) detections of the eNB (proxy, not ground truth)"}
    return rows, meta


# --------------------------------------------------------------------------------------------
# E2-real v5 (audit F09/F10/V05): prospective crop, configuration-announced new cells,
# buffered time blocks, per-split reporting
# --------------------------------------------------------------------------------------------
def e2_real_v5(root: str, enb: int, operator: str = "C", cut: str = "2025-02-08",
               size: float = 2000.0, res_m: float = 20.0, seeds=range(5), n_report=8,
               gp=None, near_db_m: float = 40.0, min_det: int = 10, buffer_s: float = 30.0,
               out_npz_dir=None, tag: str = "E2real5", region=None):
    """Crop = a pre-registered region (results/v5/regions_v5.json, chosen from historical
    positions only); no drive GPS or RSRP of the event day defines it. (The dataset's cell
    information has no entry for this eNB, so a descriptor-centred crop is not possible.) Vocabulary = cells with >= min_det detections BEFORE `cut`, plus the new eNB's cell IDs
    (announced by configuration). Cut-day snapshots: 2-min blocks, a random half unlabelled per
    seed; test snapshots within `buffer_s` of any unlabelled snapshot are dropped. Results are
    reported per split (no pooling across overlapping splits)."""
    gp = gp or {"ls": 60.0, "sig_f": 5.0, "sig_n": 6.0}
    d, ci = load_lte_scanner(root, operator)
    new_ids = sorted(d[d.enb_id == enb].cell_id.unique())
    x0, y0 = region
    days_before = np.sort(pd.to_datetime(d.time).dt.normalize().unique())
    days_before = days_before[days_before < np.datetime64(pd.Timestamp(cut))]
    st = build_matrix(d, ci, x0, y0, size, res_m=res_m, min_det=min_det, vocab_days=days_before,
                      extra_cells=new_ids)
    day = pd.to_datetime(st.snaps.time).dt.normalize()
    before = np.where(day < pd.Timestamp(cut))[0]
    after = np.where(day == pd.Timestamp(cut))[0]
    pts = st.snaps[["x", "y"]].values
    tsec = pd.to_datetime(st.snaps.time).astype("int64").values / 1e9
    new = list(np.where(st.cells.enb_id.values == enb)[0])
    if len(new) and np.isfinite(st.R[before][:, new]).sum() > 0:
        raise ValueError(f"eNB {enb} observed before {cut}")
    if not new or not np.isfinite(st.R[after][:, new]).any():
        return [], {"enb": enb, "region": [float(x0), float(y0)], "skipped": "eNB not heard in region"}
    db_old = grid_db(pts, st.R, res_m, before)
    old_cols = [c for c in range(st.R.shape[1]) if c not in new and np.isfinite(db_old.F[:, c]).any()]
    rows = []
    for s in seeds:
        rng = np.random.default_rng(s)
        blk = (tsec[after] // 120).astype(int)
        ub = np.unique(blk)
        m_un = np.isin(blk, rng.permutation(ub)[: len(ub) // 2])
        i_un, i_te = after[m_un], after[~m_un]
        if len(i_un):
            gap = np.min(np.abs(tsec[i_te][:, None] - tsec[i_un][None, :]), 1)
            i_te = i_te[gap > buffer_s]
        unlab = Meas(top_n(st.R[i_un], n_report), False, pts[i_un])
        test = Meas(top_n(st.R[i_te], n_report), True, pts[i_te])
        from scipy.spatial import cKDTree
        near = cKDTree(db_old.pts).query(test.pos)[0] <= near_db_m
        dbs = {"stale": db_old,
               "resurvey_same_day_labels": grid_db(pts, st.R, res_m, np.concatenate([before, i_un]))}
        dbs["refresh_old_only"] = U.self_refresh(db_old, unlab, res_m, cells=old_cols, min_n=8, **gp)
        site, n_sel, fit_n = np.array([np.nan, np.nan]), 0, {}
        if np.isfinite(unlab.rsrp[:, new]).any():
            site, n_sel = blind_site_estimate(db_old, unlab.rsrp, new)
        if np.isfinite(site).all():
            tw = BlindSiteTwin(site)
            aff = np.hypot(db_old.pts[:, 0] - site[0], db_old.pts[:, 1] - site[1]) < 600
            ctx = U.UpdateContext(res_m, db_old, tw, tw, new, new, aff, unlab)
            dbs["new_only_prior"] = U.twin(ctx)
            dbs["new_only_pseudo"], dg = U.twin_pseudo(ctx, return_diag=True, **gp)
            dbs["new_only_param"] = U.twin_pseudo(ctx, corr="param", **gp)
            fit_n = {str(st.cells.cell_id.values[k]): v for k, v in dg.get("fit_n", {}).items()}
            dbs["both"] = U.self_refresh(dbs["new_only_pseudo"], unlab, res_m, cells=old_cols,
                                         min_n=8, **gp)
        err = {k: errors(db.locate(test.rsrp), test.pos) for k, db in dbs.items()}
        if out_npz_dir:
            os.makedirs(out_npz_dir, exist_ok=True)
            np.savez_compressed(os.path.join(out_npz_dir, f"{tag}_{enb}_s{s}.npz"), near_db=near,
                                test_snap=st.snaps.snap.values[i_te],
                                **{f"err_{k}": v for k, v in err.items()})
        strong = d[(d.enb_id == enb) & (d.rsrp_dbm > -95)]           # validation proxy only
        cfg_site = np.array([strong.x.median() - x0, strong.y.median() - y0])
        rows.append({"seed": s, "n_unlab": int(len(i_un)), "n_test": int(len(i_te)),
                     "n_test_near_db": int(near.sum()),
                     "site_estimated": bool(np.isfinite(site).all()), "n_site_reports": int(n_sel),
                     "site_dist_to_strong_detection_median_m": float(np.hypot(*(site - cfg_site))) if np.isfinite(site).all() else None,
                     "n_unlab_with_new": int(np.isfinite(unlab.rsrp[:, new]).any(1).sum()) if new else 0,
                     "fit_n_per_new_cell": fit_n,
                     "results": {a: {k: summary(e[m]) for k, e in err.items()}
                                 for a, m in (("all", np.ones(len(near), bool)), ("near_db", near))}})
    meta = {"enb": enb, "label": "newly observed eNB (first detected on cut date; commissioning not proven)",
            "operator": operator, "cut": cut, "n_before": int(len(before)), "n_after": int(len(after)),
            "n_cells": int(st.R.shape[1]), "n_new": len(new), "buffer_s": buffer_s,
            "region": [float(x0), float(y0)], "n_new_heard_cutday": int(np.isfinite(st.R[after][:, new]).any(1).sum())}
    return rows, meta


# --------------------------------------------------------------------------------------------
# E1-real v5 (audit v4 review): rolling-origin splits, historical-only regions and sites,
# own update area per prior, placement x budget arms, real NN with equal-budget control,
# per-query identifiers.
# --------------------------------------------------------------------------------------------
def _tracks(tsec: np.ndarray, gap_s: float = 10.0, min_len: int = 3):
    """Timestamp-only track segmentation: break at gaps > gap_s; segments shorter than min_len
    become isolated reports (-1). Uses report times only (no positions)."""
    o = np.argsort(tsec)
    tid = -np.ones(len(tsec), int)
    seg, cur = 0, [o[0]] if len(o) else []
    for a, b in zip(o[:-1], o[1:]):
        if tsec[b] - tsec[a] > gap_s:
            if len(cur) >= min_len:
                tid[cur] = seg; seg += 1
            cur = []
        cur.append(b)
    if len(cur) >= min_len:
        tid[cur] = seg
    return tid


def e1_real_v5(root: str, bkm_tif: str, operator: str, region, n_hist_days: int, n_enb: int = 6,
               max_test_days: int = 3, res_m: float = 20.0, size: float = 2000.0, unet=None,
               nn: bool = True, gp=None, affected_radius_m: float = 600.0, near_db_m: float = 40.0,
               min_strong: int = 200, gnss_frac: float = 0.10, out_dir: str | None = None,
               tag: str = "E1real5", log=print):
    """Historical days (first n_hist_days) build the DB and choose the hidden-eNB candidates
    (strongest historical observation counts). Later days with >= 50 snapshots in the region are
    ordered in time; for each of the last `max_test_days` of them (test day T), the update data
    are ALL later days strictly before T (rolling origin: DB -> update -> test in time order).
    Methods never read update-side positions except the declared GNSS arms."""
    from scipy.spatial import cKDTree
    from .twin import DigitalTwin
    gp = gp or {"ls": 60.0, "sig_f": 5.0, "sig_n": 6.0}
    d, ci = load_lte_scanner(root, operator)
    d["day"] = pd.to_datetime(d.time).dt.normalize()
    days = np.sort(d.day.unique().astype("datetime64[ns]"))
    hist, later = days[:n_hist_days], days[n_hist_days:]
    x0, y0 = region
    scene = load_bkm_scene(bkm_tif, x0, y0, size, 5.0)
    st = build_matrix(d, ci, x0, y0, size, res_m=res_m, min_det=50, vocab_days=hist)
    sday = pd.to_datetime(st.snaps.time).dt.normalize().values.astype("datetime64[ns]")
    tsec = pd.to_datetime(st.snaps.time).astype("int64").values / 1e9
    i_hist = np.where(np.isin(sday, hist))[0]
    pts = st.snaps[["x", "y"]].values
    cnt = {}
    for e, g in st.cells.groupby("enb_id"):
        if np.isfinite(g.x).all() and (100 < g.x.mean() < size - 100) and (100 < g.y.mean() < size - 100):
            cnt[e] = int((st.R[i_hist][:, g.index] > -95).sum())
    cand = [e for e in sorted(cnt, key=lambda e: -cnt[e]) if cnt[e] >= min_strong][:n_enb]
    ldays = np.array([x for x in later if (sday == x).sum() >= 50])
    meta = {"operator": operator, "region_origin": [float(x0), float(y0)],
            "hist_days": [str(x)[:10] for x in hist], "later_days_with_data": [str(x)[:10] for x in ldays],
            "candidates": [int(c) for c in cand], "n_cells": int(st.R.shape[1])}
    if len(ldays) < 2 or not cand:
        meta["skipped"] = "fewer than 2 later days with >= 50 snapshots, or no candidate"
        return [], meta
    test_idx = list(range(max(1, len(ldays) - max_test_days), len(ldays)))
    rows = []
    for enb in cand:
        new = list(np.where(st.cells.enb_id.values == enb)[0])
        site = st.cells.loc[new, ["x", "y"]].mean().values
        R_hidden = st.R.copy(); R_hidden[:, new] = np.nan
        db_old = grid_db(pts, R_hidden, res_m, i_hist)
        net = network_from_cells(st.cells)
        calib = [c.cell_id for c in net.cells if c.active and c.cell_id not in new]
        tw = DigitalTwin(scene, net, k_bldg_db=1.0)
        try:
            cal = tw.calibrate(db_old, calib, rng=np.random.default_rng(int(enb)))
        except (ValueError, np.linalg.LinAlgError) as ex:      # too little historical data
            meta.setdefault("calibration_failed", []).append([int(enb), str(ex)[:80]])
            log(f"{operator} {enb} calibration failed: {ex}")
            continue
        fr = st.cells.freq_khz.values
        for c in new:
            same = [tw.c[k] for k in calib if k in tw.c and fr[k] == fr[c]]
            tw.c[c] = float(np.median(same)) if same else 0.0
        new_ok = [c for c in new if net.cells[c].active]
        stw = StatTwin(st.cells); stw.calibrate(db_old, calib)
        bo = U.best_server(db_old)
        aff_b = U.affected_area(tw, tw, db_old.pts, new_ok, new_ok, best_old=bo)
        aff_u = U.affected_area(stw, stw, db_old.pts, new_ok, new_ok, best_old=bo)   # own area
        kd = cKDTree(db_old.pts)
        for j in test_idx:
            jf = os.path.join(out_dir, f"{tag}{operator}_{enb}_{str(ldays[j])[:10]}.json") if out_dir else None
            if jf and os.path.exists(jf):
                rows.append(json.load(open(jf))); continue
            i_un = np.where(np.isin(sday, ldays[:j]))[0]
            i_te = np.where(sday == ldays[j])[0]
            rng = np.random.default_rng(int(enb) * 1000 + j)
            unlab = Meas(top_n(st.R[i_un], 8), False, pts[i_un])
            test = Meas(top_n(st.R[i_te], 8), True, pts[i_te])
            tid = _tracks(tsec[i_un])
            ctx = U.UpdateContext(res_m, db_old, tw, tw, new_ok, new_ok, aff_b, unlab)
            ctx_h = U.UpdateContext(res_m, db_old, tw, tw, new_ok, new_ok, aff_b, unlab,
                                    track_id=tid, t_s=tsec[i_un])
            ctx_u = U.UpdateContext(res_m, db_old, stw, stw, new_ok, new_ok, aff_u, unlab)
            gsel = rng.random(len(i_un)) < gnss_frac          # declared GNSS label budget
            g10 = np.where(gsel[:, None], pts[i_un], np.nan)
            gall = pts[i_un].copy()                            # diagnostic: every report labelled
            gi = db_old.nearest(pts[i_un], res_m)
            on_old = np.linalg.norm(db_old.pts[gi] - pts[i_un], axis=1) <= res_m
            dbs = {"stale": db_old,
                   "uma_prior": U.twin(ctx_u),
                   "uma_prior_pseudo": U.twin_pseudo(ctx_u, **gp),
                   "bkm_twin": U.twin(ctx),
                   "bkm_twin_pseudo_min5": U.twin_pseudo(ctx, min_fit=5, **gp),
                   "bkm_twin_hmm": U.twin_pseudo(ctx_h, **gp),
                   "bkm_twin_param": U.twin_pseudo(ctx, corr="param", **gp),
                   "bkm_twin_gnss10": U.twin_pseudo(ctx, gnss_pos=g10, gnss_only=True, min_fit=5, **gp),
                   "bkm_twin_gnss_all": U.twin_pseudo(ctx, gnss_pos=gall, gnss_only=True, **gp),
                   "resurvey_aug": grid_db(pts, st.R, res_m, np.concatenate([i_hist, i_un])),
                   }
            dbs["bkm_twin_pseudo"], diag = U.twin_pseudo(ctx, return_diag=True, **gp)
            _, diag_h = U.twin_pseudo(ctx_h, return_diag=True, **gp)
            # fixed-grid labelled reference: old DB + labelled update reports on old pixels only
            fx = db_old.copy()
            lab = grid_db(pts, st.R, res_m, i_un[on_old])
            li = db_old.nearest(lab.pts, res_m)
            for c in new_ok:
                v = lab.F[:, c]; ok = np.isfinite(v)
                fx.F[li[ok], c] = v[ok]
            dbs["resurvey_fixed"] = fx
            if unet is not None:
                dbs["bkm_twin_pseudo_unet"] = U.twin_pseudo(ctx, unet=unet, **gp)
            errs = {k: errors(db.locate(test.rsrp), test.pos) for k, db in dbs.items()}
            if nn:
                from .ai import PositioningModel
                base = PositioningModel(st.R.shape[1], (size, size), seed=int(rng.integers(1 << 30)))
                base.train_db(db_old, epochs=40, res_m=res_m)
                mods = {"nn_stale": base}
                for key, name in [("stale", "nn_ft_old_control"), ("bkm_twin", "nn_ft_regen"),
                                  ("resurvey_aug", "nn_ft_resurvey")]:
                    m = base.copy(); m.finetune(dbs[key], res_m=res_m); mods[name] = m
                for k, m in mods.items():
                    errs[k] = errors(m.predict(test.rsrp), test.pos)
            dist_site = np.hypot(test.pos[:, 0] - site[0], test.pos[:, 1] - site[1])
            near = kd.query(test.pos)[0] <= near_db_m
            masks = {"all": np.ones(len(i_te), bool), "affected": dist_site <= affected_radius_m,
                     "near_db": near, "affected_near": (dist_site <= affected_radius_m) & near}
            # diagnostics: placement error of accepted update reports (uses GPS, never fed back)
            row = {"operator": operator, "enb": int(enb), "test_day": str(ldays[j])[:10],
                   "update_days": [str(x)[:10] for x in ldays[:j]], "n_update": int(len(i_un)),
                   "n_test": int(len(i_te)), "n_gnss10": int(gsel.sum()),
                   "fit_n_point": diag.get("fit_n", {}), "fit_n_hmm": diag_h.get("fit_n", {}),
                   "tracked_share": float((tid >= 0).mean()), "res": {}}
            for mk, mm in masks.items():
                row["res"][mk] = {k: summary(e[mm]) for k, e in errs.items()} if mm.any() else {}
            rows.append(row)
            if out_dir:
                json.dump(row, open(jf, "w"), default=float)
                np.savez_compressed(jf[:-5] + ".npz", test_snap=st.snaps.snap.values[i_te],
                                    **{f"err_{k}": v for k, v in errs.items()},
                                    **{f"mask_{k}": v for k, v in masks.items()})
            log(f"{operator} {enb} {str(ldays[j])[:10]} upd={len(i_un)} test={len(i_te)} aff={masks['affected'].sum()} "
                + " ".join(f"{k}={row['res']['affected'].get(k, {}).get('p50', float('nan')):.0f}"
                           for k in ["stale", "bkm_twin", "bkm_twin_pseudo", "bkm_twin_gnss_all", "resurvey_aug", "nn_ft_regen"]))
    return rows, meta
