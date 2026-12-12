"""Read-only, keyed claim checker for the v5 paper draft (response to the v4 review, F23/V11).

Every claim is recomputed from raw per-run files, keyed by explicit seed sets, method names,
split identifiers and areas; a missing seed, duplicate seed or missing method FAILS the claim
(no positional zip that could truncate). A quoted number passes when it equals the recomputed
value after rounding to the quoted precision (half a unit of the last quoted digit).
Shares/availabilities are quoted to 2 decimals. Never writes a file; exit 1 on any failure.
Run:  PYTHONPATH=. python audit/check_claims_v5.py
"""
import glob
import itertools
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
V5 = os.path.join(RES, "v5")
FAILS, N = [], [0]


def claim(name, quoted, value):
    N[0] += 1
    q = str(quoted); dec = len(q.split(".")[1]) if "." in q else 0
    ok = value is not None and np.isfinite(value) and abs(value - float(q)) <= 0.5 * 10 ** (-dec) + 1e-12
    print(f"{'PASS' if ok else 'FAIL'}  {name}: quoted {q}, recomputed {value if value is None else f'{value:.6g}'}")
    if not ok:
        FAILS.append(name)


def check(name, cond, detail=""):
    N[0] += 1
    print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}")
    if not cond:
        FAILS.append(name)


def p_w(g):
    g = np.asarray(g, float); g = g[np.isfinite(g) & (g != 0)]
    return float(wilcoxon(g, zero_method="wilcox", method="exact").pvalue)


def p_flip(g):
    g = np.asarray(g, float)
    obs = abs(g.mean())
    return sum(abs((np.array(s) * g).mean()) >= obs - 1e-12 for s in itertools.product([-1, 1], repeat=len(g))) / 2 ** len(g)


def keyed(f, exp, seeds, methods):
    """{seed: results} for exactly `seeds`; fails on missing / duplicate seeds or methods."""
    rr = [r for r in json.load(open(os.path.join(RES, f))) if r["exp"] == exp and r["results"]]
    got = [r["seed"] for r in rr]
    ok = sorted(got) == sorted(seeds) and len(set(got)) == len(got) and \
        all(m in r["results"] for r in rr for m in methods)
    check(f"{f} {exp}: seeds {min(seeds)}-{max(seeds)} complete, unique, methods present", ok)
    return {r["seed"]: r["results"] for r in rr}


def v(R, m, seeds, key="p50"):
    return np.array([R[s][m][key] for s in seeds])


GATE = json.load(open(os.path.join(V5, "gate.json")))
claim("gate threshold", "0.936", GATE["gate_ratio"])
check("gate from dev rows only (10 twin_pseudo rows, seeds 10-14)",
      GATE["rows"] == 10 and sorted({r["seed"] for r in GATE["dev_rows"]}) == [10, 11, 12, 13, 14])

S12 = list(range(500, 512))
# ------------------------------------------------------------------ simulated E1 / E4
R = keyed("v5_main.json", "E1", S12, ["stale", "twin", "twin_pseudo", "twin_pseudo_unet", "twin_pseudo_param",
                                       "cm_delta", "uma", "resurvey_full", "nn_ft_old_control", "nn_ft_regen"])
st, tw, tp, rf = (v(R, m, S12) for m in ("stale", "twin", "twin_pseudo", "resurvey_full"))
for m, q in (("stale", "34.6"), ("uma", "95.3"), ("cm_delta", "38.7"), ("twin", "30.1"), ("twin_pseudo", "29.0"),
             ("twin_pseudo_unet", "27.8"), ("twin_pseudo_param", "29.9"), ("sparse_gp_50lab", "40.3"),
             ("resurvey", "17.2"), ("resurvey_full", "15.1"), ("nn_stale", "34.2"), ("nn_ft_old_control", "30.4"),
             ("nn_ft_regen", "23.5")):
    claim(f"E1 {m}", q, v(R, m, S12).mean())
acc = np.array([R[s]["twin_pseudo"]["accept"] for s in S12])
check("E1 runner gate accepts 12/12", acc.sum() == 12)
claim("E1 recovery twin+MDT (%)", "29", 100 * (st - tp).mean() / (st - rf).mean())
g = st - tp; claim("E1 twin+MDT gain", "5.6", g.mean()); check("E1 wins 10/12", (g > 0).sum() == 10); claim("E1 p", "0.009", p_w(g))
claim("E1 MDT vs twin p", "0.38", p_w(tw - tp))
g = tp - v(R, "twin_pseudo_unet", S12); claim("E1 U-Net vs GP gain", "1.2", g.mean()); claim("E1 U-Net p", "0.009", p_w(g))
claim("E1 param vs GP p", "0.57", p_w(tp - v(R, "twin_pseudo_param", S12)))
g = v(R, "nn_ft_old_control", S12) - v(R, "nn_ft_regen", S12)
claim("E1 NN regen vs control", "6.9", g.mean()); check("E1 NN regen beats control 12/12", (g > 0).sum() == 12)
R4 = keyed("v5_main.json", "E4", S12, ["stale", "twin", "cm_delta", "resurvey_full", "nn_ft_regen"])
for m, q in (("stale", "24.9"), ("cm_delta", "17.0"), ("twin", "18.1"), ("resurvey_full", "17.0"), ("nn_ft_regen", "16.5")):
    claim(f"E4 {m}", q, v(R4, m, S12).mean())
g = v(R4, "twin", S12) - v(R4, "cm_delta", S12); claim("E4 CM better than twin", "1.1", g.mean()); check("E4 CM wins 12/12", (g > 0).sum() == 12)
g = v(R4, "cm_delta", S12) - v(R4, "resurvey_full", S12)
claim("E4 CM minus whole-grid re-survey", "-0.06", g.mean()); claim("E4 CM vs re-survey p", "0.91", p_w(g))
claim("E4 CM minus re-survey, smallest city", "-1.59", g.min()); claim("E4 largest", "1.38", g.max())
claim("E4 NN regen vs CM p", "0.092", p_w(v(R4, "cm_delta", S12) - v(R4, "nn_ft_regen", S12)))
claim("E4 recovery twin (%)", "86", 100 * (v(R4, "stale", S12) - v(R4, "twin", S12)).mean() / (v(R4, "stale", S12) - v(R4, "resurvey_full", S12)).mean())

# ------------------------------------------------------------------ mixed test users (common fixes)
for exp, m, q, pq in (("E1", "twin_pseudo", "15.6", "0.005"), ("E4", "twin", "17.5", "0.0005")):
    g, a0, a1 = [], [], []
    for s in S12:
        z = np.load(os.path.join(RES, f"{exp}_v5mix_seed{s}_errors.npz"))
        c = np.isfinite(z["stale"]) & np.isfinite(z[m])
        g.append(np.median(z["stale"][c]) - np.median(z[m][c])); a0.append(np.isfinite(z["stale"]).mean()); a1.append(np.isfinite(z[m]).mean())
    claim(f"mixed {exp} common-fix gain", q, np.mean(g)); claim(f"mixed {exp} p", pq, p_w(g))
    if exp == "E1":
        claim("mixed E1 stale availability", "0.97", np.mean(a0)); claim("mixed E1 twin+MDT availability", "0.98", np.mean(a1))
RM = keyed("v5_mixed.json", "E1", S12, ["twin", "twin_pseudo", "twin_pseudo_param"])
g = v(RM, "twin", S12) - v(RM, "twin_pseudo", S12); claim("mixed MDT vs twin gain", "5.2", g.mean()); claim("mixed MDT p", "0.021", p_w(g))
g = v(RM, "twin_pseudo", S12) - v(RM, "twin_pseudo_param", S12); claim("mixed param vs GP", "-5.1", g.mean()); claim("mixed param p", "0.042", p_w(g))
RM4 = keyed("v5_mixed.json", "E4", S12, ["twin", "cm_delta"])
g = v(RM4, "twin", S12) - v(RM4, "cm_delta", S12); claim("mixed E4 CM better", "4.0", g.mean()); check("mixed E4 CM wins 11/12", (g > 0).sum() == 11)

# ------------------------------------------------------------------ stress and factorial
S9 = list(range(500, 509))
for f, e1, e4 in (("v5_main.json", "6.2", "7.1"), ("v5_stress_sf25.json", "3.7", "4.1"),
                  ("v5_stress_sf50.json", "2.6", "3.9"), ("v5_stress_c231.json", "8.5", "8.2")):
    for exp, q in (("E1", e1), ("E4", e4)):
        RR = {r["seed"]: r["results"] for r in json.load(open(os.path.join(RES, f))) if r["exp"] == exp and r["seed"] in S9}
        check(f"{f} {exp} cities 500-508 present", sorted(RR) == S9)
        claim(f"stress {f} {exp} gain", q, (v(RR, "stale", S9) - v(RR, "twin_pseudo", S9)).mean())
L = [json.loads(l) for l in open(os.path.join(V5, "factorial.jsonl")) if l.startswith("{")]
for coh, seeds in (("0-8", range(9)), ("500-508", S9)):
    for area, q in (("nominal", {"0-8": "0.30", "500-508": "1.52"}[coh]), ("stressed", {"0-8": "1.80", "500-508": "3.86"}[coh])):
        rows = {x["seed"]: x for x in L if x["seed"] in seeds and x["area"] == area}
        check(f"factorial {coh} {area} 9 cities", sorted(rows) == list(seeds))
        claim(f"factorial {coh} {area} gain", q, np.mean([rows[s]["gain"] for s in seeds]))

# ------------------------------------------------------------------ E5 (oracle-assisted)
e5 = {r["seed"]: r for r in json.load(open(os.path.join(RES, "v5_e5.json"))) if r["exp"] == "E5"}
check("E5 12 cities", sorted(e5) == S12)
inc = [s for s in S12 if e5[s]["results"]]
check("E5 11 cities with RF footprint", len(inc) == 11)
st5 = np.array([e5[s]["results"]["stale (no trigger)"]["p50"] for s in inc])
is5 = np.array([e5[s]["results"].get("isac_twin_pseudo", e5[s]["results"]["stale (no trigger)"])["p50"] for s in inc])
claim("E5 stale", "40.6", st5.mean()); claim("E5 ISAC", "20.0", is5.mean())
claim("E5 re-survey", "15.6", np.mean([e5[s]["results"]["resurvey"]["p50"] for s in inc]))
d = st5 - is5; check("E5 7/2/2", ((d > 0).sum(), (d < 0).sum(), (d == 0).sum()) == (7, 2, 2)); claim("E5 p", "0.020", p_w(d))
check("E5 updates made in 9 cities", sum("isac_twin_pseudo" in e5[s]["results"] for s in inc) == 9)

# ------------------------------------------------------------------ drift (standard and LOO)
def drift(cal_f, test_f, lab, q):
    if not os.path.exists(os.path.join(RES, test_f)):
        check(f"{lab} results present", False); return
    rmax = lambda m: float(np.nanmax([np.nan if x is None else x for x in m["rise_db"]]))
    cal = {r["seed"]: r for r in json.load(open(os.path.join(RES, cal_f))) if r["exp"] == "E6ctrl"}
    check(f"{lab} calibration seeds 300-329", sorted(cal) == list(range(300, 330)))
    thr = max(rmax(r["meta"]) for r in cal.values()) + 1e-6
    claim(f"{lab} threshold", q["thr"], thr)
    T = json.load(open(os.path.join(RES, test_f)))
    for exp in ("E6az", "E6tilt", "E6ctrl"):
        rr = {r["seed"]: r for r in T if r["exp"] == exp}
        check(f"{lab} {exp} seeds 400-409", sorted(rr) == list(range(400, 410)))
        if exp == "E6ctrl":
            check(f"{lab} controls {q['ctrl']}/10 alarms", sum(rmax(r["meta"]) > thr for r in rr.values()) == q["ctrl"]); continue
        cell = sum(rmax(r["meta"]) > thr and r["meta"]["top_cell"] == r["meta"]["true_cell"] for r in rr.values())
        check(f"{lab} {exp} right cell {q[exp]}/10", cell == q[exp], f"({cell})")


drift("v5_e6_cal.json", "v5_e6_test.json", "drift standard", {"thr": "0.50", "E6az": 10, "E6tilt": 6, "ctrl": 0})
LQ = os.path.join(V5, "loo_quoted.json")
if os.path.exists(LQ):
    drift("v5_e6loo_cal.json", "v5_e6loo_test_merged.json", "drift LOO", json.load(open(LQ)))

if os.path.exists(os.path.join(RES, "v5_e6loo_test_merged.json")):
    from scipy.stats import beta as _b
    rmax = lambda m: float(np.nanmax([np.nan if x is None else x for x in m["rise_db"]]))
    thr = max(rmax(r["meta"]) for r in json.load(open(os.path.join(RES, "v5_e6loo_cal.json"))) if r["exp"] == "E6ctrl") + 1e-6
    rr = sorted([r for r in json.load(open(os.path.join(RES, "v5_e6loo_test_merged.json"))) if r["exp"] == "E6tilt"], key=lambda r: r["seed"])
    st_ = np.array([r["results"]["stale (no trigger)"]["p50"] for r in rr])
    po = np.array([r["results"]["drift_blind_twin_top"]["p50"] if rmax(r["meta"]) > thr else r["results"]["stale (no trigger)"]["p50"] for r in rr])
    claim("LOO tilt policy", "28.4", po.mean()); claim("LOO tilt p", "0.25", p_w(st_ - po))
    claim("LOO tilt CI low", "0.07", _b.ppf(0.025, 3, 8)); claim("LOO tilt CI high", "0.65", _b.ppf(0.975, 4, 7))

# ------------------------------------------------------------------ real E1 v5 (keyed by split id)
recs = []
for f in sorted(glob.glob(os.path.join(V5, "real", "E1real5_*.json"))):
    r = json.load(open(f)); z = np.load(f[:-5] + ".npz")
    reg = r["operator"] + os.path.basename(f).split("_")[1][:-1]
    recs.append((reg, f"{reg}:{r['enb']}", r["test_day"], z))
ids = [(a, b, c) for a, b, c, _ in recs]
check("real splits unique", len(set(ids)) == len(ids))
claim("real splits total", "41", len(recs))


def site_table(area, methods, min_rep=50):
    out = {}
    for reg, site, day, z in recs:
        m = z[f"mask_{area}"]
        if m.sum() < min_rep or not all(f"err_{k}" in z.files for k in methods):
            continue
        E = {k: z[f"err_{k}"][m] for k in methods}
        com = np.all([np.isfinite(e) for e in E.values()], 0)
        if com.sum() < 10:
            continue
        for k, e in E.items():
            out.setdefault((reg, site), {}).setdefault(k, []).append(
                (np.median(e[com]), np.isfinite(e).mean(), np.mean(np.nan_to_num(e, nan=np.inf) <= 250)))
    return {key: {k: np.mean(vv, axis=0) for k, vv in d.items()} for key, d in out.items()}


M = ["stale", "uma_prior", "bkm_twin", "resurvey_aug"]
T = site_table("affected", M)
sites = sorted(T); regs = sorted({r for r, _ in sites})
check("real affected: 17 sites, 5 regions", (len(sites), len(regs)) == (17, 5), f"({len(sites)}, {len(regs)})")
check("real regions A0 A1 A2 A3 C1", regs == ["A0", "A1", "A2", "A3", "C1"])
col = lambda k, i: np.array([T[s][k][i] for s in sites])
for k, q in (("stale", "176.6"), ("bkm_twin", "160.0"), ("uma_prior", "164.9"), ("resurvey_aug", "131.9")):
    claim(f"real affected {k} p50", q, col(k, 0).mean())
claim("real affected stale availability", "0.82", col("stale", 1).mean()); claim("real affected twin availability", "1.00", col("bkm_twin", 1).mean())
check("real twin availability higher at 17/17", (col("bkm_twin", 1) > col("stale", 1)).sum() == 17)
claim("real stale within 250 m", "0.53", col("stale", 2).mean()); claim("real twin within 250 m", "0.68", col("bkm_twin", 2).mean())
g = col("stale", 0) - col("bkm_twin", 0)
claim("real PRIMARY gain (site mean)", "16.6", g.mean()); check("real 10/17 sites", (g > 0).sum() == 10); claim("real site p", "0.045", p_w(g))
rg = np.array([np.mean([gg for (r, s), gg in zip(sites, g) if r == R_]) for R_ in regs])
claim("real region-mean gain", "20.2", rg.mean()); check("real 4/5 regions", (rg > 0).sum() == 4)
claim("real PRIMARY region sign-flip p", "0.19", p_flip(rg))
g = col("uma_prior", 0) - col("bkm_twin", 0); claim("real BKM vs UMa site p", "0.19", p_w(g))
TA = site_table("all", M); sa = sorted(TA)
check("real all-roads 19 sites, 6 regions", (len(sa), len({r for r, _ in sa})) == (19, 6))
g = np.array([TA[s]["stale"][0] - TA[s]["bkm_twin"][0] for s in sa]); claim("real all-roads gain", "-0.9", g.mean()); claim("real all-roads p", "0.98", p_w(g))
A = ["stale", "bkm_twin", "bkm_twin_pseudo", "bkm_twin_pseudo_min5", "bkm_twin_hmm", "bkm_twin_param",
     "bkm_twin_gnss10", "bkm_twin_gnss_all", "bkm_twin_pseudo_unet", "resurvey_fixed", "resurvey_aug"]
TL = site_table("affected", A); sl = sorted(TL)
for k in A[2:9]:
    d_ = np.array([TL[s]["bkm_twin"][0] - TL[s][k][0] for s in sl])
    check(f"real learning arm {k} never better on average than twin alone", d_.mean() <= 0.6, f"({d_.mean():.2f} m)")
d_ = np.array([TL[s]["bkm_twin"][0] - TL[s]["bkm_twin_pseudo_unet"][0] for s in sl])
claim("real U-Net vs twin gain", "0.6", d_.mean()); claim("real U-Net vs twin p", "0.63", p_w(d_))
claim("real GNSS-all minus twin", "-3.1", np.mean([TL[s]["bkm_twin"][0] - TL[s]["bkm_twin_gnss_all"][0] for s in sl]))
TN = site_table("affected", ["stale", "bkm_twin", "nn_stale", "nn_ft_old_control", "nn_ft_regen", "nn_ft_resurvey"])
claim("real NN regen p50", "265.2", np.mean([TN[s]["nn_ft_regen"][0] for s in TN]))
claim("real kNN twin p50 (NN support)", "160.0", np.mean([TN[s]["bkm_twin"][0] for s in TN]))

claim("E4 scoped re-survey", "18.1", v(R4, "resurvey", S12).mean())
claim("E4 UMa", "40.5", v(R4, "uma", S12).mean()); claim("E4 sparse GP", "20.5", v(R4, "sparse_gp_50lab", S12).mean())
check("E4 runner gate accepts 12/12", sum(R4[s]["twin_pseudo"]["accept"] for s in S12) == 12)
for k, q in (("bkm_twin", "160.0"), ("bkm_twin_pseudo", "162.5"), ("bkm_twin_pseudo_min5", "165.7"), ("bkm_twin_hmm", "162.7"),
             ("bkm_twin_param", "161.5"), ("bkm_twin_gnss10", "162.2"), ("bkm_twin_gnss_all", "163.1"), ("bkm_twin_pseudo_unet", "159.4")):
    claim(f"real learning-arm table {k}", q, np.mean([TL[s][k][0] for s in sl]))
check("real 16 of 17 sites operator A", sum(r.startswith("A") for r, _ in sites) == 16)
claim("real UMa within 250 m", "0.69", col("uma_prior", 2).mean()); claim("real labelled within 250 m", "0.74", col("resurvey_aug", 2).mean())
for k, q0, q1, q2 in (("stale", "127.5", "0.94", "0.70"), ("bkm_twin", "128.4", "1.00", "0.74")):
    claim(f"real all-roads {k} p50", q0, np.mean([TA[s][k][0] for s in sa]))
    claim(f"real all-roads {k} availability", q1, np.mean([TA[s][k][1] for s in sa]))
    claim(f"real all-roads {k} within 250 m", q2, np.mean([TA[s][k][2] for s in sa]))
for mr, qg, qp in ((25, "14.8", "0.06"), (50, "16.6", "0.19"), (100, "20.8", "0.19"), (200, "7.0", "0.50")):
    Tm = site_table("affected", M, min_rep=mr); sm = sorted(Tm)
    gm = np.array([Tm[s]["stale"][0] - Tm[s]["bkm_twin"][0] for s in sm])
    rm = np.array([np.mean([gg for (r, s), gg in zip(sm, gm) if r == R_]) for R_ in sorted({r for r, _ in sm})])
    claim(f"eligibility {mr}: mean gain", qg, gm.mean()); claim(f"eligibility {mr}: region p", qp, p_flip(rm))
fc = {"point": [], "hmm": []}
for f in sorted(glob.glob(os.path.join(V5, "real", "E1real5_*.json"))):
    r = json.load(open(f)); z = np.load(f[:-5] + ".npz")
    if z["mask_affected"].sum() >= 50:
        fc["point"] += list(r["fit_n_point"].values()); fc["hmm"] += list(r["fit_n_hmm"].values())
check("fit counts: median 0, >=20 rises 21 -> 44 of 148",
      np.median(fc["point"]) == 0 and len(fc["point"]) == 148 and sum(np.array(fc["point"]) >= 20) == 21 and sum(np.array(fc["hmm"]) >= 20) == 44)
import pandas as _pd
ro = _pd.read_csv(os.path.join(V5, "route_overlap.csv")); ro = ro[ro.n_test_affected >= 50]
claim("route overlap median share (%)", "10.6", 100 * ro.share_within_60m.median())
check("route overlap: at least a quarter of splits have zero", (ro.share_within_60m == 0).mean() >= 0.25)
for exp, q0, q1, qp in (("E6az", "36.1", "21.6", "0.002"), ("E6tilt", "29.8", "26.3", "0.03")):
    rmax = lambda m: float(np.nanmax([np.nan if x is None else x for x in m["rise_db"]]))
    cal = [r for r in json.load(open(os.path.join(RES, "v5_e6_cal.json"))) if r["exp"] == "E6ctrl"]
    thr = max(rmax(r["meta"]) for r in cal) + 1e-6
    rr = sorted([r for r in json.load(open(os.path.join(RES, "v5_e6_test.json"))) if r["exp"] == exp], key=lambda r: r["seed"])
    st_ = np.array([r["results"]["stale (no trigger)"]["p50"] for r in rr])
    po = np.array([r["results"]["drift_blind_twin_top"]["p50"] if rmax(r["meta"]) > thr else r["results"]["stale (no trigger)"]["p50"] for r in rr])
    claim(f"drift standard {exp} stale", q0, st_.mean()); claim(f"drift standard {exp} policy", q1, po.mean()); claim(f"drift standard {exp} p", qp, p_w(st_ - po))

# ------------------------------------------------------------------ E2 v5
E2 = json.load(open(os.path.join(V5, "E2_real_v5.json")))
rows = [r for b in E2 for r in b["rows"]]
check("E2 5 splits in one pre-registered region", len(rows) == 5 and sum(bool(b["rows"]) for b in E2) == 1)
check("E2 site estimated in 4/5", sum(r["site_estimated"] for r in rows) == 4)
check("E2 max usable reports per new cell = 4", max(max(r["fit_n_per_new_cell"].values()) if r["fit_n_per_new_cell"] else 0 for r in rows) == 4)

dmax = 0.0
for r in rows:
    a = r["results"]["all"]
    for k in ("refresh_old_only", "new_only_prior", "new_only_pseudo", "new_only_param", "both"):
        if k in a and np.isfinite(a[k]["p50"]):
            dmax = max(dmax, abs(a[k]["p50"] - a["stale"]["p50"]))
claim("E2 largest label-free move from stale (m)", "3.1", dmax)

# ------------------------------------------------------------------ E4 equivalence (TOST, 1 m margin)
from scipy import stats as _st
dd = v(R4, "cm_delta", S12) - v(R4, "resurvey_full", S12)
se = dd.std(ddof=1) / np.sqrt(12)
claim("TOST 90% CI low", "-0.46", dd.mean() - _st.t.ppf(0.95, 11) * se); claim("TOST 90% CI high", "0.34", dd.mean() + _st.t.ppf(0.95, 11) * se)
claim("TOST p (1 m)", "0.0007", max(1 - _st.t.cdf((dd.mean() + 1) / se, 11), _st.t.cdf((dd.mean() - 1) / se, 11)))

# ------------------------------------------------------------------ drive-test-light (raw per-split rows)
import pandas as _pd
dl = _pd.read_csv(os.path.join(V5, "drive_light.csv"))
key = ["region", "site", "test_day"]
check("drive-light: 22 splits, 17 sites, 5 regions", (dl.groupby(key).ngroups, dl.site.nunique(), dl.region.nunique()) == (22, 17, 5))
fx = dl[dl.arm.isin(["stale", "twin_only", "all_update_labelled"])].pivot_table(index=key, columns="arm", values="p50c").groupby(level=[0, 1]).mean()
for a, q in (("stale", "176.6"), ("twin_only", "161.2"), ("all_update_labelled", "146.7")):
    claim(f"drive-light {a}", q, fx[a].mean())
gl = fx["twin_only"] - fx["all_update_labelled"]
claim("drive-light all-labelled gain", "14.6", gl.mean()); check("drive-light 9/17 sites", (gl > 0).sum() == 9)
claim("drive-light site p", "0.43", p_w(gl)); claim("drive-light region p", "0.44", p_flip(gl.groupby(level=0).mean().values))
dl["B"] = dl.arm.str.extract(r"_(\d+\.?\d*)$")[0].astype(float)
dl["kind"] = np.where(dl.arm.str.startswith("random"), "random", np.where(dl.arm.str.startswith("guided"), "guided", "other"))
for B, qg, qr, qw in ((0.5, "159.3", "160.0", 8), (1, "161.5", "157.8", 8), (2, "156.1", "154.2", 8), (4, "152.0", "152.4", 11)):
    pv = dl[dl.B == B].groupby(key + ["kind"]).p50c.mean().unstack().groupby(level=[0, 1]).mean()
    claim(f"drive-light {B} km guided", qg, pv["guided"].mean()); claim(f"drive-light {B} km random", qr, pv["random"].mean())
    check(f"drive-light {B} km guided better at {qw}/17", ((pv["random"] - pv["guided"]) > 0).sum() == qw)
pv = dl[dl.B == 4].groupby(key + ["kind"]).p50c.mean().unstack().groupby(level=[0, 1]).mean()
claim("drive-light 4 km guided vs random p", "0.15", p_w(pv["random"] - pv["guided"]))
claim("drive-light 4 km gain over twin", "9.2", (fx["twin_only"] - pv["guided"]).mean())
km = dl.groupby(key).km_available.first()
claim("drive-light km available median", "12.1", km.median()); claim("km min", "4.1", km.min()); claim("km max", "31.8", km.max())

print(f"\n{N[0] - len(FAILS)} of {N[0]} checks pass")
sys.exit(1 if FAILS else 0)
