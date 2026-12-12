"""Audit sanity tests.  Run:  PYTHONPATH=. python -m pytest -q audit/test_sanity.py
Each test documents one property the results depend on."""
import ast
import json
import os
import re

import numpy as np
import pytest

from fpsim.fingerprint import FingerprintDB, errors, hmm_track_positions
from fpsim.measurements import Meas, measure, random_street_points
from fpsim.network import Cell, antenna_gain_db, hex_network
from fpsim.propagation import PropagationModel, pl_uma
from fpsim.scene import synthetic_city
from fpsim.update import gp_fit_predict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


# ---------------------------------------------------------------- physics and formulas
def test_uma_los_matches_tr38901_formula():
    d2, hb, hu, fc = np.array([100.0]), 25.0, 1.5, 1.8
    d3 = np.sqrt(d2 ** 2 + (hb - hu) ** 2)
    expect = 28.0 + 22 * np.log10(d3) + 20 * np.log10(fc)      # PL1, d2D < d'BP
    assert np.allclose(pl_uma(d2, hb, hu, fc, np.array([True])), expect)


def test_uma_nlos_never_below_los():
    d = np.linspace(10, 3000, 300)
    los = pl_uma(d, 25.0, 1.5, 1.8, np.ones_like(d, bool))
    nlos = pl_uma(d, 25.0, 1.5, 1.8, np.zeros_like(d, bool))
    assert np.all(nlos >= los - 1e-9)


def test_antenna_pattern_boresight_and_3db_point():
    c = Cell(0, 0, 0.0, 0.0, h=30.0, az_deg=0.0, tilt_deg=0.0)
    far = 1e5      # elevation ~0 deg, so only the horizontal pattern matters
    g0 = antenna_gain_db(c, np.array([far]), np.array([0.0]))
    g65 = antenna_gain_db(c, np.array([far * np.cos(np.radians(32.5))]),
                          np.array([far * np.sin(np.radians(32.5))]))
    assert abs(g0[0] - 15.0) < 0.05 and abs(g0[0] - g65[0] - 3.0) < 0.1


def test_truth_shadowing_is_persistent_per_site():
    sc = synthetic_city(seed=3)
    m = PropagationModel(sc, seed=3)
    assert np.array_equal(m.shadow_field(1), m.shadow_field(1))
    assert not np.allclose(m.shadow_field(1), m.shadow_field(2))


# ---------------------------------------------------------------- positioning core
@pytest.fixture(scope="module")
def small_world():
    sc = synthetic_city(seed=11)
    net = hex_network(sc.size_xy, seed=11)
    model = PropagationModel(sc, seed=11)
    g = sc.grid_points()
    F = model.rsrp_matrix(net, g)
    F[F < -124] = np.nan
    return sc, net, model, FingerprintDB(g, F)


def test_knn_noise_free_query_returns_its_own_pixel(small_world):
    sc, net, model, db = small_world
    idx = np.random.default_rng(0).choice(len(db.pts), 200, replace=False)
    est = db.locate(db.F[idx], k=1)
    assert np.allclose(est, db.pts[idx])


def test_offset_invariant_distance_ignores_common_offset(small_world):
    sc, net, model, db = small_world
    idx = np.random.default_rng(1).choice(len(db.pts), 100, replace=False)
    a = db.locate(db.F[idx], k=1, offset_invariant=True)
    b = db.locate(db.F[idx] - 12.0, k=1, offset_invariant=True)
    assert np.allclose(a, b)


def test_hmm_on_noise_free_tracks_is_accurate(small_world):
    sc, net, model, db = small_world
    from fpsim.measurements import street_tracks
    rng = np.random.default_rng(2)
    pts = street_tracks(sc, 5, 20, rng, step_m=50.0, off_grid=False)
    R = model.rsrp_matrix(net, pts)
    R[R < -124] = np.nan
    tid = np.repeat(np.arange(5), 20)
    t = np.tile(np.arange(20) * 5.0, 5)
    est = hmm_track_positions(db, R, tid, t)
    assert np.median(errors(est, pts)) <= 10.0


def test_gp_reproduces_constant_field():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 500, (200, 2))
    y = np.full(200, 7.0)
    Xs = rng.uniform(100, 400, (50, 2))
    assert np.allclose(gp_fit_predict(X, y, Xs), 7.0, atol=1e-6)


# ---------------------------------------------------------------- leakage guards
def test_unlabelled_positions_are_hidden():
    m = Meas(np.zeros((3, 2)), False, np.ones((3, 2)))
    assert m.pos is None


def test_update_code_never_reads_true_positions():
    """No update / AI / drift module may touch `_truth_pos` (the hidden ground truth)."""
    for mod in ["update.py", "ai.py", "drift.py", "twin.py", "charting.py"]:
        src = open(os.path.join(ROOT, "fpsim", mod)).read()
        assert "_truth_pos" not in src, f"{mod} reads hidden positions"


def test_vienna_block_split_is_disjoint_by_drive_block():
    pd = pytest.importorskip("pandas")
    from fpsim.vienna import RealSetup, block_split
    t = pd.date_range("2024-06-27 10:00", periods=3000, freq="2s")
    snaps = pd.DataFrame({"x": np.zeros(3000), "y": np.zeros(3000), "time": t})
    st = RealSetup(snaps, np.zeros((3000, 1)), None, 20.0)
    a, b, c = block_split(st, np.random.default_rng(0))
    assert len(set(a) & set(b)) == len(set(a) & set(c)) == len(set(b) & set(c)) == 0
    blk = (t.astype("int64") // int(120e9)).values
    sets = [set(blk[a]), set(blk[b]), set(blk[c])]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])


def test_seed_sets_are_disjoint():
    test, dev = set(range(0, 9)), set(range(10, 15))
    unet_train, unet_val = set(range(100, 120)), set(range(120, 124))
    drift_cal, drift_test = set(range(300, 330)), set(range(400, 410))
    groups = [test, dev, unet_train, unet_val, drift_cal, drift_test]
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            assert not (groups[i] & groups[j])


# ---------------------------------------------------------------- reproducibility
def test_e4_dev_seed_reproduces_stored_v5_result():
    """Re-run E4 seed 10 (v5 dev config) and compare every method's median with
    results/v5_dev.json. kNN ties are broken deterministically (v5), so the result must not
    depend on the BLAS build."""
    p = os.path.join(RES, "v5_dev.json")
    if not os.path.exists(p):
        pytest.skip("v5_dev.json not present")
    from fpsim.scenarios import Config, e4_reconfiguration
    stored = [r for r in json.load(open(p)) if r["exp"] == "E4" and r["seed"] == 10][0]["results"]
    res, _, _ = e4_reconfiguration(Config(seed=10, eval_area="true"))
    for k, v in stored.items():
        if isinstance(v, dict) and "p50" in v:
            assert abs(res[k]["p50"] - v["p50"]) < 1e-6, k


def test_vienna_bearing_convention_cardinal_points():
    """Source azimuth is clockwise from geographic north; the model uses CCW from east.
    North->90, East->0, South->270, West->180 (within the ~2 deg grid convergence)."""
    pytest.importorskip("pyproj")
    from fpsim.vienna import source_bearing_to_grid
    g = source_bearing_to_grid([16.37] * 4, [48.21] * 4, [0, 90, 180, 270])
    want = np.array([90, 0, 270, 180])
    diff = (g - want + 180) % 360 - 180
    assert np.all(np.abs(diff) < 4.0), g


def test_ray_tracing_is_batch_invariant():
    from fpsim.propagation import ray_obstruction
    sc = synthetic_city(seed=5)
    rng = np.random.default_rng(0)
    pts = rng.uniform(0, 1500, (300, 2))
    los_b, runs_b = ray_obstruction(sc, 700.0, 700.0, 30.0, pts)
    for i in range(0, 300, 7):
        los_1, runs_1 = ray_obstruction(sc, 700.0, 700.0, 30.0, pts[i:i + 1])
        assert los_1[0] == los_b[i] and runs_1[0] == runs_b[i]


def test_after_twin_receives_full_calibration_state():
    from fpsim.scenarios import Config, _twin_pair, survey
    from fpsim.twin import cm_view
    sc = synthetic_city(seed=6)
    net = hex_network(sc.size_xy, seed=6)
    model = PropagationModel(sc, seed=6)
    rng = np.random.default_rng(0)
    db, _ = survey(model, net, sc.grid_points(), rng, 1)
    v = cm_view(net, rng)
    tb, ta, _ = _twin_pair(sc, sc, v, v, db, [c.cell_id for c in net.cells], Config(seed=6), rng)
    assert np.array_equal(tb.w, ta.w) and tb.a == ta.a and tb.b == ta.b and tb.c == ta.c
    P = sc.grid_points()[:200]
    for c in (0, 5, 9):          # zero change => identical predictions
        assert np.allclose(tb.predict(c, P), ta.predict(c, P))


def test_no_fix_for_reports_without_known_cells(small_world):
    sc, net, model, db = small_world
    q = np.full((3, db.F.shape[1]), np.nan)
    unknown = np.where(~db.known_cols)[0]
    if len(unknown):
        q[0, unknown[0]] = -80.0
    est = db.locate(q)
    assert np.all(np.isnan(est))
    from fpsim.fingerprint import summary
    s = summary(np.array([1.0, np.nan, 3.0, np.nan]))
    assert s["avail"] == 0.5 and s["p50"] == 2.0


def test_label_free_methods_ignore_hidden_positions():
    """F24: shuffling the hidden positions of the unlabelled and hold-out reports must leave
    every method's result unchanged (E1, dev city 10, ~1 min)."""
    from fpsim.scenarios import Config, e1_site_addition
    a, _, _ = e1_site_addition(Config(seed=10, eval_area="true"))
    b, _, _ = e1_site_addition(Config(seed=10, eval_area="true", permute_unlab_truth=True))
    assert a.keys() == b.keys()
    for k in a:
        assert a[k]["p50"] == b[k]["p50"] and a[k]["p95"] == b[k]["p95"], k


def test_knn_tie_break_is_deterministic():
    """v5 (audit V12): identical fingerprints tie; the chosen neighbours must be the lowest grid
    indices regardless of column order of the arithmetic."""
    from fpsim.fingerprint import FingerprintDB
    F = np.full((10, 3), -90.0)
    db = FingerprintDB(np.c_[np.arange(10) * 10.0, np.zeros(10)], F)
    I, _ = db.candidates(np.array([[-90.0, -90.0, -90.0]]), k=5)
    assert list(I[0]) == [0, 1, 2, 3, 4]


def test_param_correction_recovers_cell_offsets():
    """v5 (audit V03): two cells with constant residuals -6 / +6 dB and no slope."""
    from fpsim.update import param_correction
    p1, p2 = np.linspace(-102, -98, 5), np.linspace(-72, -68, 5)
    th = param_correction({0: (np.full(5, -6.0), p1), 1: (np.full(5, 6.0), p2)}, prior_n=0)
    assert abs(th[0][0] + 6) < 1e-9 and abs(th[1][0] - 6) < 1e-9 and abs(th[0][1]) < 1e-9


def test_nearest_maps_nofix_to_minus_one():
    """v5 (audit V09): a NaN position must not fall back to grid row 0."""
    from fpsim.fingerprint import FingerprintDB
    db = FingerprintDB(np.array([[10.0, 10.0], [30.0, 10.0]]), np.full((2, 1), -90.0))
    assert list(db.nearest(np.array([[np.nan, np.nan], [30.0, 10.0]]), 20.0)) == [-1, 1]
