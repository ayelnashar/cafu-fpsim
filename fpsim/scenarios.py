"""Change scenarios on the SYNTHETIC city.  Every result produced here is simulated.

E1  site addition (site integration: new 3-sector site + neighbour tilt retune)
E4  reconfiguration (tilt / azimuth / power change on existing cells)
E5  new building, detected by monostatic ISAC sensing
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from . import update as U
from .fingerprint import FingerprintDB, errors, summary
from .isac import SensingParams, detect_changes, estimate_building, footprint_iou
from .measurements import make_mdt, measure, random_street_points
from .network import hex_network
from .propagation import PropagationModel
from .scene import synthetic_city
from .twin import DigitalTwin, apply_deltas, cm_view


@dataclass
class Config:
    seed: int = 0
    n_unlab: int = 3000          # unlabelled MDT-like reports after the change
    n_test: int = 1500           # labelled test reports in the affected area (evaluation only)
    n_sparse_lab: int = 50       # labelled samples for the sparse-GP baseline
    n_pru: int = 7               # PRUs over the 2.25 km^2 area (~3 per km^2)
    survey_passes: int = 2
    cm_pos_sigma_m: float = 20.0
    cm_az_sigma_deg: float = 5.0
    twin_k_bldg_db: float = 1.0  # twin's prior on building-crossing loss (truth uses 2.0)
    holdout_frac: float = 0.2
    refine_sites: bool = True    # twin geometry calibration against the historical DB
    gate_ratio: float = 0.75     # verification threshold, calibrated on dev seeds 10-14
    truth_steer_insensitive: float = 0.0   # physics stress test (truth only), see propagation
    truth_pl_family: str = "uma"
    nn: bool = False             # evaluate the neural positioning model lifecycle
    nn_epochs: int = 40
    unet_path: str = ""          # pretrained U-Net (results/unet_pretrained.pt) -> twin_pseudo_unet
    eval_area: str = "twin"      # "twin": test points in the twin-estimated affected area;
                                 # "true": in the TRULY affected area (audit robustness check)
    # MDT realism (default): 40 % indoor point reports, 40 % outdoor track reports,
    # 20 % outdoor point reports, device offsets N(0, 3 dB)
    indoor_frac: float = 0.4
    device_sigma_db: float = 3.0
    track_frac: float = 0.4
    gp: dict = field(default_factory=lambda: {"ls": 60.0, "sig_f": 5.0, "sig_n": 5.0})
    # v4 (audit follow-up)
    test_mix: str = "outdoor"    # "mixed": 40 % indoor test users + device offsets for all (F19)
    permute_unlab_truth: bool = False   # label-separation check (F24): shuffles hidden positions
    drift_loo: bool = False      # drift statistic with the tested cell left out of localisation
    # v6 coverage-aware policy (CAFU): thresholds swept on dev cities, frozen value in cafu_kappa0
    cafu_kappas: tuple = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.01)
    cafu_kappa0: float = -1.0    # < 0: not frozen yet (only the sweep arms are produced)


def survey(model, net, grid, rng, passes):
    R = model.rsrp_matrix(net, grid)
    return FingerprintDB.from_survey(grid, [measure(model, net, grid, rng, max_report=None,
                                                    true_map=R) for _ in range(passes)]), R


def _twin_pair(scene_b, scene_a, view_b, view_a, db_old, calib_cells, cfg, rng):
    view_b, view_a = copy.deepcopy(view_b), copy.deepcopy(view_a)
    tb = DigitalTwin(scene_b, view_b, k_bldg_db=cfg.twin_k_bldg_db)
    moves = tb.refine_sites(db_old, calib_cells) if cfg.refine_sites else {}
    for c in view_a.cells:                       # carry geometry corrections to the after-view
        if c.site_id in moves:
            c.x, c.y = view_b.cells[c.cell_id].x, view_b.cells[c.cell_id].y
    cal = tb.calibrate(db_old, calib_cells, rng=rng)
    cal["site_moves_m"] = {int(k): [float(v[0]), float(v[1])] for k, v in moves.items()}
    ta = DigitalTwin(scene_a, view_a, k_bldg_db=cfg.twin_k_bldg_db)
    ta.a, ta.b, ta.c, ta.w = tb.a, tb.b, dict(tb.c), tb.w.copy()   # full calibration state
    return tb, ta, cal


def _run_methods(ctx, model_a, net_a, grid, cfg, rng, survey_after, held, prus, extra=None,
                 eval_mask=None, raw_views=None):
    aff_pts = grid[ctx.affected if eval_mask is None else eval_mask]
    if cfg.permute_unlab_truth:                 # hidden positions shuffled: label-free methods
        for m_ in (ctx.unlab, held):            # must give identical results (F24)
            m_._truth_pos = m_._truth_pos[np.random.default_rng(999).permutation(len(m_._truth_pos))]
    test_pts = random_street_points_from(aff_pts, cfg.n_test, rng)
    if cfg.test_mix == "mixed":
        test = _mixed_test(model_a, net_a, aff_pts, cfg, rng)
    else:
        test = measure(model_a, net_a, test_pts, rng)
    lab_pts = random_street_points_from(aff_pts, cfg.n_sparse_lab, rng)
    lab = measure(model_a, net_a, lab_pts, rng)
    dbs = {"stale": U.stale(ctx), "uma": U.uma(ctx), "twin": U.twin(ctx),
           f"sparse_gp_{cfg.n_sparse_lab}lab": U.sparse_gp(ctx, lab, **cfg.gp)}
    dbs["twin_pseudo"], diag = U.twin_pseudo(ctx, return_diag=True, **cfg.gp)
    if ctx.track_id is not None and (ctx.track_id >= 0).any():
        dbs["twin_pseudo_no_hmm"] = U.twin_pseudo(ctx, use_tracks=False, **cfg.gp)
    unet = load_unet(cfg.unet_path)
    if unet is not None and ctx.new_cells:
        dbs["twin_pseudo_unet"] = U.twin_pseudo(ctx, unet=unet, **cfg.gp)
    if ctx.new_cells:                           # 2-parameter correction, pooled prior (v4)
        dbs["twin_pseudo_param"] = U.twin_pseudo(ctx, corr="param", **cfg.gp)
        dbs["twin_pseudo_param_gp"] = U.twin_pseudo(ctx, corr="param+gp", **cfg.gp)
    dbs["resurvey"] = U.resurvey(ctx, survey_after)
    dbs["resurvey_full"] = survey_after.copy()          # whole-grid labelled reference (F13)
    if raw_views is not None:
        dbs["cm_delta"] = U.cm_delta(ctx, *raw_views)    # raw-CM baseline (F02)
    # v6: coverage-aware policy. Learner = U-Net residual when available, else GP.
    learned = dbs.get("twin_pseudo_unet", dbs["twin_pseudo"])
    cm_db = dbs.get("cm_delta")
    cov_info = {}
    for k0 in cfg.cafu_kappas:
        dbs[f"cafu_k{k0:g}"], cov_info = U.policy(ctx, cm_db, learned, diag, k0)
    if cfg.cafu_kappa0 >= 0:
        dbs["cafu"], cov_info = U.policy(ctx, cm_db, learned, diag, cfg.cafu_kappa0)
    diag = {k: v for k, v in diag.items() if k not in ("pseudo0", "conf0")}
    diag["cafu"] = cov_info
    if extra:
        dbs.update(extra)
    res, errs = {}, {}
    if raw_views is not None:                   # v6: Cell-ID baseline (site of strongest cell, CM)
        va = raw_views[1]
        sites = np.array([[c.x, c.y] for c in va.cells])
        r_ = np.where(np.isfinite(test.rsrp), test.rsrp, -np.inf)
        best = r_.argmax(1)
        est = sites[best].astype(float)
        est[~np.isfinite(r_.max(1))] = np.nan
        errs["cellid"] = errors(est, test.pos)
        res["cellid"] = summary(errs["cellid"])
    for name, db in dbs.items():
        e = errors(db.locate(test.rsrp), test.pos)
        errs[name] = e
        res[name] = summary(e)
        res[name].update(U.verify(db, ctx, held, prus))
    # label-free gate, relative to the stale DB (threshold calibrated on dev seeds)
    ref = res["stale"]["consistency_db"]
    for name in res:
        if "consistency_db" in res[name]:
            res[name]["accept"] = bool(res[name]["consistency_db"] <= cfg.gate_ratio * ref)
    if cfg.nn:
        best = "twin_pseudo_unet" if "twin_pseudo_unet" in dbs else "twin_pseudo"
        for name, e in nn_lifecycle(ctx, dbs, best, grid, test, cfg).items():
            errs[name], res[name] = e, summary(e)
    return res, errs, diag


_UNET = {}


def load_unet(path):
    if not path:
        return None
    if path not in _UNET:
        import torch
        from .ai import ResUNet
        m = ResUNet()
        m.load_state_dict(torch.load(path, map_location="cpu"))
        _UNET[path] = m
    return _UNET[path]


def nn_lifecycle(ctx, dbs, regen_key, grid, test, cfg):
    """Neural positioning model (LMF-side) across the change:
    nn_stale            model trained on the old DB, kept as is
    nn_ft_regen         fine-tuned on the DB regenerated by the framework (no labels)
    nn_ft_regen_reports fine-tuned on the regenerated DB + confident pseudo-labelled reports
    nn_ft_resurvey      fine-tuned on the labelled re-survey DB (oracle)"""
    from .ai import PositioningModel
    from .fingerprint import hmm_track_positions
    extent = (float(grid[:, 0].max()) + 5.0, float(grid[:, 1].max()) + 5.0)
    base = PositioningModel(ctx.db_old.F.shape[1], extent, seed=cfg.seed)
    base.train_db(ctx.db_old, epochs=cfg.nn_epochs)
    models = {"nn_stale": base}
    m = base.copy()                             # equal-budget control: same fine-tuning on the
    m.finetune(ctx.db_old)                      # UNCHANGED old DB (audit F16)
    models["nn_ft_old_control"] = m
    for key, name in [(regen_key, "nn_ft_regen"), ("resurvey", "nn_ft_resurvey")]:
        m = base.copy()
        m.finetune(dbs[key])
        models[name] = m
    regen = dbs[regen_key]
    Ur = ctx.unlab.rsrp
    est, spread = regen.locate(Ur, return_spread=True)
    conf = spread <= np.nanquantile(spread, 0.5)
    if ctx.track_id is not None and (ctx.track_id >= 0).any():
        est = hmm_track_positions(regen, Ur, ctx.track_id, ctx.t_s)
        conf = conf | (ctx.track_id >= 0)
    m = base.copy()
    m.finetune(regen, reports=(Ur[conf], est[conf]))
    models["nn_ft_regen_reports"] = m
    out = {}
    for k, v in models.items():
        q = test.rsrp
        if k in ("nn_stale", "nn_ft_old_control"):   # a stale model ignores cells it has never seen (as stale kNN does)
            q = np.where(ctx.db_old.known_cols[None, :], q, np.nan)
        out[k] = errors(v.predict(q), test.pos)
    return out


def random_street_points_from(pts, n, rng):
    p = pts[rng.integers(0, len(pts), n)].astype(float)
    return p + rng.uniform(-5, 5, p.shape)


def _common(cfg):
    rng = np.random.default_rng(cfg.seed)
    scene = synthetic_city(seed=cfg.seed)
    net = hex_network(scene.size_xy, seed=cfg.seed)
    grid = scene.grid_points()
    model = PropagationModel(scene, seed=cfg.seed, steer_insensitive=cfg.truth_steer_insensitive,
                             pl_family=cfg.truth_pl_family)
    return rng, scene, net, grid, model


def _mixed_test(model_a, net_a, aff_pts, cfg, rng, indoor_frac=0.4, near_m=30.0):
    """End-user test reports: 60 % outdoor + 40 % indoor (entry loss N(15, 5) dB common +
    N(0, 2) dB per cell), all with a device offset N(0, cfg.device_sigma_db). Indoor users lie
    within `near_m` of the evaluation area. Scored at their true (indoor) position."""
    from scipy.spatial import cKDTree
    from .measurements import indoor_points
    scene = model_a.scene
    n_in = int(indoor_frac * cfg.n_test)
    cand = indoor_points(scene, 20 * n_in, rng)
    d, _ = cKDTree(aff_pts).query(cand)
    cand = cand[d <= near_m]
    pin = cand[rng.permutation(len(cand))[:n_in]] if len(cand) else np.zeros((0, 2))
    pout = random_street_points_from(aff_pts, cfg.n_test - len(pin), rng)
    P = np.vstack([pout, pin])
    ind = np.r_[np.zeros(len(pout), bool), np.ones(len(pin), bool)]
    T = model_a.rsrp_matrix(net_a, P)
    off = rng.normal(0, cfg.device_sigma_db, len(P)) - np.where(ind, rng.normal(15.0, 5.0, len(P)), 0.0)
    T = T + off[:, None] + np.where(ind[:, None], rng.normal(0, 2.0, T.shape), 0.0)
    m = measure(model_a, net_a, P, rng, true_map=T)
    m.indoor = ind
    return m


def _unlab_and_prus(model_a, net_a, scene, cfg, rng):
    """Unlabelled MDT-like collection after the change (+ a separate hold-out draw for the
    verification gate) and PRU reports.  Track info is attached to the returned Meas."""
    kw = dict(indoor_frac=cfg.indoor_frac, device_sigma_db=cfg.device_sigma_db,
              track_frac=cfg.track_frac)
    nh = int(cfg.holdout_frac * cfg.n_unlab)
    md = make_mdt(model_a, net_a, scene, cfg.n_unlab - nh, rng, **kw)
    held = make_mdt(model_a, net_a, scene, nh, rng, **kw).meas
    unlab = md.meas
    unlab.track_id, unlab.t_s, unlab.indoor = md.track_id, md.t_s, md.indoor
    prus = measure(model_a, net_a, random_street_points(scene, cfg.n_pru, rng), rng)
    return unlab, held, prus


def _ctx(res, db_old, tb, ta, changed, new, aff, unlab):
    return U.UpdateContext(res, db_old, tb, ta, changed, new, aff, unlab,
                           track_id=getattr(unlab, "track_id", None), t_s=getattr(unlab, "t_s", None))


def _affected_truth(model, net_b, net_a, grid, changed, thr=3.0, min_level=-118.0, best_old=None):
    aff = np.zeros(len(grid), bool)
    if best_old is not None:
        min_level = np.maximum(min_level, best_old - 10.0)
    for cid in changed:
        a = model.rsrp(net_a.cells[cid], grid)
        if not net_b.cells[cid].active:
            aff |= a > min_level
        else:
            b = model.rsrp(net_b.cells[cid], grid)
            aff |= (np.abs(a - b) > thr) & (np.maximum(a, b) > min_level)
    return aff


def _pr(est, true):
    tp = (est & true).sum()
    return {"precision": float(tp / max(est.sum(), 1)), "recall": float(tp / max(true.sum(), 1)),
            "area_cells": int(est.sum())}


def e1_site_addition(cfg: Config, site_id: int | None = None):
    rng, scene, net, grid, model = _common(cfg)
    sites = sorted({c.site_id for c in net.cells})
    centre = np.array(scene.size_xy) / 2
    if site_id is None:  # pick the site nearest the centre (full neighbour ring)
        site_id = min(sites, key=lambda s: np.hypot(*(np.array([net.site_cells(s)[0].x,
                                                                 net.site_cells(s)[0].y]) - centre)))
    new = [c.cell_id for c in net.site_cells(site_id)]
    before = net.copy()
    for cid in new:
        before.cells[cid].active = False
    sx, sy = net.site_cells(site_id)[0].x, net.site_cells(site_id)[0].y
    # neighbour retune: cells within 700 m whose boresight is within 60 deg of the new site
    deltas = {}
    for c in before.cells:
        if c.active and np.hypot(c.x - sx, c.y - sy) < 700:
            bearing = np.degrees(np.arctan2(sy - c.y, sx - c.x))
            if abs((bearing - c.az_deg + 180) % 360 - 180) < 60:
                deltas[c.cell_id] = {"tilt": 2.0}
    after = apply_deltas(before, deltas, activate=new)
    changed = new + list(deltas)

    db_old, _ = survey(model, before, grid, rng, cfg.survey_passes)
    view_b = cm_view(before, rng, cfg.cm_pos_sigma_m, cfg.cm_az_sigma_deg)
    view_a = apply_deltas(view_b, deltas, activate=new)
    calib = [c.cell_id for c in before.cells if c.active and c.cell_id not in changed]
    tb, ta, cal = _twin_pair(scene, scene, view_b, view_a, db_old, calib, cfg, rng)
    aff = U.affected_area(tb, ta, grid, changed, new, best_old=U.best_server(db_old))
    unlab, held, prus = _unlab_and_prus(model, after, scene, cfg, rng)
    ctx = _ctx(scene.res_m, db_old, tb, ta, changed, new, aff, unlab)
    survey_after, _ = survey(model, after, grid, rng, cfg.survey_passes)
    aff_true = _affected_truth(model, before, after, grid, changed, best_old=U.best_server(db_old))
    res, errs, diag = _run_methods(ctx, model, after, grid, cfg, rng, survey_after, held, prus,
                                   eval_mask=aff_true if cfg.eval_area == "true" else None,
                                   raw_views=(view_b, view_a))
    meta = {"scenario": "E1_site_addition", "site": site_id, "n_new": len(new),
            "eval_area": cfg.eval_area,
            "n_retuned": len(deltas), "calibration": cal, "diag": diag,
            "affected": _pr(aff, aff_true)}
    return res, errs, meta


def e4_reconfiguration(cfg: Config):
    rng, scene, net, grid, model = _common(cfg)
    # three cells on two central sites: tilt +4, azimuth +30, power -6
    centre = np.array(scene.size_xy) / 2
    order = sorted(net.cells, key=lambda c: np.hypot(c.x - centre[0], c.y - centre[1]))
    picks = [order[0].cell_id, order[1].cell_id, order[3].cell_id]
    deltas = {picks[0]: {"tilt": 4.0}, picks[1]: {"az": 30.0}, picks[2]: {"p": -6.0}}
    before, after = net, apply_deltas(net, deltas)
    changed = list(deltas)
    db_old, _ = survey(model, before, grid, rng, cfg.survey_passes)
    view_b = cm_view(before, rng, cfg.cm_pos_sigma_m, cfg.cm_az_sigma_deg)
    view_a = apply_deltas(view_b, deltas)
    calib = [c.cell_id for c in before.cells if c.cell_id not in changed]
    tb, ta, cal = _twin_pair(scene, scene, view_b, view_a, db_old, calib, cfg, rng)
    aff = U.affected_area(tb, ta, grid, changed, [], best_old=U.best_server(db_old))
    unlab, held, prus = _unlab_and_prus(model, after, scene, cfg, rng)
    ctx = _ctx(scene.res_m, db_old, tb, ta, changed, [], aff, unlab)
    survey_after, _ = survey(model, after, grid, rng, cfg.survey_passes)
    aff_true = _affected_truth(model, before, after, grid, changed, best_old=U.best_server(db_old))
    res, errs, diag = _run_methods(ctx, model, after, grid, cfg, rng, survey_after, held, prus,
                                   eval_mask=aff_true if cfg.eval_area == "true" else None,
                                   raw_views=(view_b, view_a))
    meta = {"scenario": "E4_reconfiguration", "deltas": {int(k): v for k, v in deltas.items()},
            "eval_area": cfg.eval_area,
            "calibration": cal, "diag": diag,
            "affected": _pr(aff, aff_true)}
    return res, errs, meta


def _find_plaza(scene, w_m, d_m):
    """Largest open area that fits a w x d building, away from the edges."""
    from scipy.ndimage import uniform_filter
    open_ = (scene.heights == 0).astype(float)
    kw, kd = int(w_m / scene.res_m), int(d_m / scene.res_m)
    frac = uniform_filter(open_, size=(kd, kw), mode="constant")
    m = 15
    frac[:m], frac[-m:], frac[:, :m], frac[:, -m:] = 0, 0, 0, 0
    i, j = np.unravel_index(np.argmax(frac), frac.shape)
    return (j - kw // 2) * scene.res_m, (i - kd // 2) * scene.res_m


def e5_building_isac(cfg: Config, w=60.0, d=80.0, h=45.0, n_sensors=None, sp=None, n_unlab=20000):
    """New building in an open plaza.  No CM event exists, so without sensing the operator has
    no trigger and keeps the stale DB.  ISAC detects the change and updates the twin geometry.
    Evaluation uses the TRULY affected area (true RSRP change > 3 dB for a cell within 10 dB
    of the best server), shared by all methods."""
    rng, scene_b, net, grid_b, _ = _common(cfg)
    sp = sp or SensingParams()
    x0, y0 = _find_plaza(scene_b, w, d)
    scene_a = scene_b.copy()
    scene_a.add_building(x0, y0, w, d, h)
    true_box = {"x0": x0, "y0": y0, "w": w, "d": d, "h": h}
    model_b = PropagationModel(scene_b, seed=cfg.seed)
    model_a = PropagationModel(scene_a, seed=cfg.seed)
    # Historical DB keeps its full PRE-change grid (it cannot know the future footprint, F14);
    # test users are drawn only where it is still outdoor after the change.
    grid = grid_b
    outdoor_after = scene_a.height_at(grid_b) == 0

    db_old, Rb = survey(model_b, net, grid, rng, cfg.survey_passes)
    survey_after, Ra = survey(model_a, net, grid, rng, cfg.survey_passes)
    best_old = U.best_server(db_old)
    rel = np.maximum(-118.0, best_old - 10.0)[:, None]
    aff_true = ((np.abs(Ra - Rb) > 3.0) & (np.maximum(Ra, Rb) > rel)).any(1) & outdoor_after
    view = cm_view(net, rng, cfg.cm_pos_sigma_m, cfg.cm_az_sigma_deg)
    calib = [c.cell_id for c in net.cells]

    sites = {}
    for c in net.cells:
        sites.setdefault(c.site_id, (c.x, c.y, c.h))
    bc = np.array([x0 + w / 2, y0 + d / 2])
    # fixed sensor set chosen without knowledge of the change: all sites (or the first n by id)
    sensors = list(sites.values()) if n_sensors is None else list(sites.values())[:n_sensors]
    pts = detect_changes(scene_b, scene_a, sensors, sp, rng)
    est = estimate_building(pts, h, sp, rng)
    meta = {"scenario": "E5_building_isac", "true_box": true_box, "isac_points": int(len(pts)),
            "est_box": est, "iou": footprint_iou(est, true_box) if est else 0.0,
            "sensor_dist_m": [float(np.hypot(s[0] - bc[0], s[1] - bc[1])) for s in sensors]}

    cfg_u = copy.copy(cfg)
    cfg_u.n_unlab = n_unlab                                # ~1 week of MDT reports
    unlab, held, prus = _unlab_and_prus(model_a, net, scene_a, cfg_u, rng)
    changed_all = [c.cell_id for c in net.cells]

    def ctx_for(scene_twin):
        tb, ta, cal = _twin_pair(scene_b, scene_twin, view, view, db_old, calib, cfg, rng)
        ch = [c for c in changed_all
              if (np.abs(ta.predict(c, grid) - tb.predict(c, grid)) > 3.0).mean() > 0.002]
        aff = U.affected_area(tb, ta, grid, ch, [], best_old=best_old)
        return _ctx(scene_b.res_m, db_old, tb, ta, ch, [], aff, unlab), cal

    scene_isac = scene_b.copy()
    if est:
        scene_isac.add_building(est["x0"], est["y0"], est["w"], est["d"], est["h"])
    ctx_isac, cal = ctx_for(scene_isac)
    ctx_orc, _ = ctx_for(scene_a)
    meta["calibration"] = cal
    meta["affected"] = {"isac_vs_true": _pr(ctx_isac.affected, aff_true),
                        "oracle_geom_vs_true": _pr(ctx_orc.affected, aff_true),
                        "true_cells": int(aff_true.sum())}

    if aff_true.sum() < 5:
        meta["no_material_effect"] = True     # building changes no fingerprint by > 3 dB
        return {}, {}, meta
    test = measure(model_a, net, random_street_points_from(grid[aff_true], cfg.n_test, rng), rng)
    lab = measure(model_a, net, random_street_points_from(grid[ctx_orc.affected | aff_true],
                                                          cfg.n_sparse_lab, rng), rng)
    ctx_true_area = U.UpdateContext(scene_b.res_m, db_old, ctx_orc.twin_before, ctx_orc.twin_after,
                                    changed_all, [], aff_true, unlab)
    ctx_verify = U.UpdateContext(scene_b.res_m, db_old, ctx_orc.twin_before, ctx_orc.twin_after,
                                 ctx_orc.changed or changed_all, [], ctx_orc.affected | aff_true, unlab)
    dbs = {"stale (no trigger)": U.stale(ctx_isac),
           "resurvey": U.resurvey(ctx_true_area, survey_after),
           "resurvey_full": survey_after.copy(),
           f"sparse_gp_{cfg.n_sparse_lab}lab": U.sparse_gp(ctx_true_area, lab, **cfg.gp)}
    if ctx_isac.changed:
        dbs["isac_twin"] = U.twin(ctx_isac)
        dbs["isac_twin_pseudo"] = U.twin_pseudo(ctx_isac, correct_reconfigured=True, **cfg.gp)
    dbs["oracle_geom_twin"] = U.twin(ctx_orc)
    dbs["oracle_geom_twin_pseudo"] = U.twin_pseudo(ctx_orc, correct_reconfigured=True, **cfg.gp)
    res, errs = {}, {}
    if raw_views is not None:                   # v6: Cell-ID baseline (site of strongest cell, CM)
        va = raw_views[1]
        sites = np.array([[c.x, c.y] for c in va.cells])
        r_ = np.where(np.isfinite(test.rsrp), test.rsrp, -np.inf)
        best = r_.argmax(1)
        est = sites[best].astype(float)
        est[~np.isfinite(r_.max(1))] = np.nan
        errs["cellid"] = errors(est, test.pos)
        res["cellid"] = summary(errs["cellid"])
    for name, db in dbs.items():
        e = errors(db.locate(test.rsrp), test.pos)
        errs[name], res[name] = e, summary(e)
        res[name].update(U.verify(db, ctx_verify, held, prus))
    ref = res["stale (no trigger)"]["consistency_db"]
    for name in res:
        if "consistency_db" in res[name]:
            res[name]["accept"] = bool(res[name]["consistency_db"] <= cfg.gate_ratio * ref)
    return res, errs, meta


def e6_unreported_fault(cfg: Config, fault: tuple = ("az", 40.0), control: bool = False):
    """E6: an antenna fault with NO CM record (e.g. rotated by wind, slipped tilt).
    control=True: no fault, to measure the false-alarm behaviour of the monitor."""
    from .drift import cell_residual_stats, detect, infer_delta
    rng, scene, net, grid, model = _common(cfg)
    centre = np.array(scene.size_xy) / 2
    cid = min(net.cells, key=lambda c: np.hypot(c.x - centre[0], c.y - centre[1])).cell_id
    true_delta = {} if control else {cid: {fault[0]: fault[1]}}
    after = apply_deltas(net, true_delta)
    db_old, _ = survey(model, net, grid, rng, cfg.survey_passes)
    view = cm_view(net, rng, cfg.cm_pos_sigma_m, cfg.cm_az_sigma_deg)
    calib = [c.cell_id for c in net.cells]
    tb, ta_true, cal = _twin_pair(scene, scene, view, apply_deltas(view, true_delta), db_old,
                                  calib, cfg, rng)
    # monitoring: one unlabelled period before and one after
    un_b, _, _ = _unlab_and_prus(model, net, scene, cfg, rng)
    un_a, held, prus = _unlab_and_prus(model, after, scene, cfg, rng)
    stat_b = cell_residual_stats(db_old, un_b.rsrp, scene.res_m, loo=cfg.drift_loo)
    stat_a = cell_residual_stats(db_old, un_a.rsrp, scene.res_m, loo=cfg.drift_loo)
    alarm, rise = detect(stat_b, stat_a)
    meta = {"scenario": "E6_unreported_fault", "control": control, "true_cell": int(cid),
            "true_delta": true_delta.get(cid, {}), "alarm_cell": alarm,
            "max_rise_db": float(np.nanmax(rise)), "true_cell_rise_db": float(rise[cid]),
            "rise_db": [None if not np.isfinite(v) else float(v) for v in rise],
            "n_unlab": cfg.n_unlab,
            "calibration": cal}
    # Blind inference is ALWAYS run for the cell with the largest rise ("top cell"), so that
    # any alarm threshold can be applied afterwards without re-running (analysis.drift_heldout).
    top = int(np.nanargmax(rise))
    inf_top, info_top = infer_delta(tb, db_old, un_a.rsrp, top, scene.res_m)
    meta.update({"top_cell": top, "inferred_top": inf_top})

    def blind_update(cell, delta):
        vb = copy.deepcopy(tb.view)
        ta_b = DigitalTwin(scene, apply_deltas(vb, {cell: delta}), k_bldg_db=cfg.twin_k_bldg_db)
        ta_b.a, ta_b.b, ta_b.w, ta_b.c = tb.a, tb.b, tb.w.copy(), dict(tb.c)
        aff_b = U.affected_area(tb, ta_b, grid, [cell], [], best_old=U.best_server(db_old))
        return U.twin(_ctx(scene.res_m, db_old, tb, ta_b, [cell], [], aff_b, un_a)), aff_b

    if control:
        # cost of a FALSE alarm: the blind update applied to a healthy network, evaluated in
        # the area it changes (no change happened, so the stale DB is the correct reference)
        res, errs = {}, {}
        if inf_top is not None:
            db_fa, aff_fa = blind_update(top, inf_top)
            if aff_fa.sum() > 5:
                test = measure(model, net, random_street_points_from(grid[aff_fa], cfg.n_test, rng), rng)
                for name, db in {"stale (no trigger)": db_old, "drift_blind_twin_top": db_fa}.items():
                    e = errors(db.locate(test.rsrp), test.pos)
                    errs[name], res[name] = e, summary(e)
        return res, errs, meta
    inferred, info = (None, {})
    if alarm is not None:        inferred, info = infer_delta(tb, db_old, un_a.rsrp, alarm, scene.res_m)
    meta.update({"inferred_delta": inferred, "inference": info})
    # evaluation area: where the TRUE change matters (oracle-CM twin)
    aff = U.affected_area(tb, ta_true, grid, [cid], [], best_old=U.best_server(db_old))
    ctx_true = _ctx(scene.res_m, db_old, tb, ta_true, [cid], [], aff, un_a)
    survey_after, _ = survey(model, after, grid, rng, cfg.survey_passes)
    dbs = {"stale (no trigger)": U.stale(ctx_true), "oracle_cm_twin": U.twin(ctx_true),
           "resurvey": U.resurvey(ctx_true, survey_after)}
    if alarm is not None and inferred is not None:
        vb = copy.deepcopy(tb.view)
        ta_b = DigitalTwin(scene, apply_deltas(vb, {alarm: inferred}), k_bldg_db=cfg.twin_k_bldg_db)
        ta_b.a, ta_b.b, ta_b.w, ta_b.c = tb.a, tb.b, tb.w.copy(), dict(tb.c)
        aff_b = U.affected_area(tb, ta_b, grid, [alarm], [], best_old=U.best_server(db_old))
        dbs["drift_blind_twin"] = U.twin(_ctx(scene.res_m, db_old, tb, ta_b, [alarm], [], aff_b, un_a))
    else:
        dbs["drift_blind_twin"] = U.stale(ctx_true)
    if inf_top is not None:
        dbs["drift_blind_twin_top"] = blind_update(top, inf_top)[0]
    else:
        dbs["drift_blind_twin_top"] = U.stale(ctx_true)
    test = measure(model, after, random_street_points_from(grid[aff], cfg.n_test, rng), rng)
    res, errs = {}, {}
    if raw_views is not None:                   # v6: Cell-ID baseline (site of strongest cell, CM)
        va = raw_views[1]
        sites = np.array([[c.x, c.y] for c in va.cells])
        r_ = np.where(np.isfinite(test.rsrp), test.rsrp, -np.inf)
        best = r_.argmax(1)
        est = sites[best].astype(float)
        est[~np.isfinite(r_.max(1))] = np.nan
        errs["cellid"] = errors(est, test.pos)
        res["cellid"] = summary(errs["cellid"])
    for name, db in dbs.items():
        e = errors(db.locate(test.rsrp), test.pos)
        errs[name], res[name] = e, summary(e)
    return res, errs, meta
