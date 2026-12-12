"""v5 analysis (response to the v4 independent review). Read-only on results/; writes
results/v5/*.csv and results/v5/summary_v5.json.

Units and tests (declared before the v5 runs finished):
  * Simulation: unit = city; exact paired Wilcoxon signed-rank (zeros dropped).
  * Real E1: a split = (hidden eNB, test day) with update days strictly before the test day.
    Common support = test reports every compared method can position. Split medians are
    averaged within an eNB; eNB means are averaged within a region.
    PRIMARY real contrast: BKM twin delta vs stale DB, affected area (<= 600 m of the hidden
    site), common-support median; test = exact two-sided sign-flip permutation over REGIONS
    (region-mean differences). Site-level Wilcoxon is reported as a secondary sensitivity.
    Eligibility: a split enters the affected-area analysis if it has >= 50 affected-area test
    reports; the curve at 25/50/100/200 is reported.
  * Service metrics on ALL eligible queries (no common-support restriction): availability,
    share within 100 m and 250 m counting no-fix as failure.
"""
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import beta, wilcoxon

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
V5 = os.path.join(RES, "v5")
GATE = json.load(open(os.path.join(V5, "gate.json")))["gate_ratio"]
OUT, CONS = {"gate_ratio": GATE}, []


def J(f):
    return json.load(open(os.path.join(RES, f)))


def exact_p(g):
    g = np.asarray(g, float); g = g[np.isfinite(g) & (g != 0)]
    if len(g) == 0:
        return float("nan")
    return float(wilcoxon(g, zero_method="wilcox", method="exact" if len(g) <= 25 else "auto").pvalue)


def signflip_p(g):
    """Exact two-sided sign-flip permutation p for the mean of g (all 2^n patterns)."""
    g = np.asarray(g, float); g = g[np.isfinite(g)]
    n = len(g)
    if n == 0:
        return float("nan")
    obs = abs(g.mean())
    cnt = sum(abs((np.array(s) * g).mean()) >= obs - 1e-12 for s in itertools.product([-1, 1], repeat=n))
    return cnt / 2 ** n


def cp(k, n):
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return float(lo), float(hi)


def contrast(name, a, b, unit, extra=None):
    """gain = a - b (positive: b better)."""
    g = np.asarray(a, float) - np.asarray(b, float)
    d = {"contrast": name, "unit": unit, "n": int(np.isfinite(g).sum()), "mean_gain_m": float(np.nanmean(g)),
         "median_gain_m": float(np.nanmedian(g)), "wins": int((g > 0).sum()), "losses": int((g < 0).sum()),
         "ties": int((g == 0).sum()), "p_wilcoxon": exact_p(g)}
    if extra:
        d.update(extra)
    CONS.append(d)
    return d


def runs(f, exp):
    return sorted([r for r in J(f) if r["exp"] == exp and r["results"]], key=lambda r: r["seed"])


def p50(rr, m):
    return np.array([r["results"][m]["p50"] for r in rr])


def recovery(st, v, ref):
    den = np.mean(st - ref)
    return float(np.mean(st - v) / den) if abs(den) >= 2.0 else float("nan")


# ------------------------------------------------------------------ simulation
def sim(fname, tag, label):
    rows = []
    for exp in ("E1", "E4"):
        rr = runs(fname, exp)
        if not rr:
            continue
        st, rsf = p50(rr, "stale"), p50(rr, "resurvey_full")
        for m in rr[0]["results"]:
            if "p50" not in rr[0]["results"][m]:
                continue
            v = p50(rr, m)
            rows.append({"cohort": label, "exp": exp, "method": m, "cities": len(rr), "p50": v.mean(),
                         "p95": np.mean([r["results"][m]["p95"] for r in rr]),
                         "avail": np.mean([r["results"][m].get("avail", np.nan) for r in rr]),
                         "recovery_vs_whole_grid_knn_resurvey": recovery(st, v, rsf) if not m.startswith("nn_") else np.nan})
        acc = np.array([r["results"]["twin_pseudo"]["accept"] for r in rr])
        pol = np.where(acc, p50(rr, "twin_pseudo"), st)
        rows.append({"cohort": label, "exp": exp, "method": f"twin_pseudo, gate {GATE:.3f} (runner decision)",
                     "cities": len(rr), "p50": pol.mean(), "recovery_vs_whole_grid_knn_resurvey": recovery(st, pol, rsf),
                     "accepted": f"{acc.sum()}/{len(rr)}"})
        contrast(f"[{label}] {exp} twin+MDT vs stale", st, p50(rr, "twin_pseudo"), "city")
        contrast(f"[{label}] {exp} gated policy vs stale", st, pol, "city")
        contrast(f"[{label}] {exp} raw CM delta vs twin", p50(rr, "twin"), p50(rr, "cm_delta"), "city")
        contrast(f"[{label}] {exp} whole-grid re-survey vs raw CM delta", p50(rr, "cm_delta"), rsf, "city")
        if exp == "E1":
            contrast(f"[{label}] E1 MDT (GP) vs twin only", p50(rr, "twin"), p50(rr, "twin_pseudo"), "city")
            for m in ("twin_pseudo_param", "twin_pseudo_param_gp", "twin_pseudo_unet"):
                if m in rr[0]["results"]:
                    contrast(f"[{label}] E1 {m} vs twin+GP", p50(rr, "twin_pseudo"), p50(rr, m), "city")
        if "nn_ft_old_control" in rr[0]["results"]:
            ns, nc, nf, nr = (p50(rr, k) for k in ("nn_stale", "nn_ft_old_control", "nn_ft_regen", "nn_ft_resurvey"))
            contrast(f"[{label}] {exp} NN regen vs NN equal-budget control", nc, nf, "city")
            rows.append({"cohort": label, "exp": exp, "method": "NN recovery vs NN fine-tuned on SCOPED re-survey, control baseline",
                         "cities": len(rr), "p50": nf.mean(), "recovery_vs_whole_grid_knn_resurvey": np.nan,
                         "nn_recovery_scoped_ref": recovery(nc, nf, nr)})
            contrast(f"[{label}] {exp} NN regen vs kNN on CM delta", p50(rr, "cm_delta"), nf, "city")
    return rows


def mixed_common(fname="v5_mixed.json"):
    """Common-fix gain and availability for mixed test users (audit F19 / F10)."""
    out = []
    for exp, m in (("E1", "twin_pseudo"), ("E4", "twin")):
        g, av_s, av_m = [], [], []
        for s in range(500, 512):
            z = np.load(os.path.join(RES, f"{exp}_v5mix_seed{s}_errors.npz"))
            a, b = z["stale"], z[m]
            c = np.isfinite(a) & np.isfinite(b)
            g.append(np.median(a[c]) - np.median(b[c])); av_s.append(np.isfinite(a).mean()); av_m.append(np.isfinite(b).mean())
        d = contrast(f"[mixed] {exp} {m} vs stale, common fixes", np.array(g), np.zeros(len(g)), "city")
        out.append({"exp": exp, "method": m, "common_fix_gain_m": float(np.mean(g)), "p": d["p_wilcoxon"],
                    "avail_stale": float(np.mean(av_s)), "avail_method": float(np.mean(av_m))})
    pd.DataFrame(out).round(4).to_csv(os.path.join(V5, "mixed_common_fix.csv"), index=False)
    return out


def drift(cal_f, test_f, label):
    if not (os.path.exists(os.path.join(RES, cal_f)) and os.path.exists(os.path.join(RES, test_f))):
        return []
    rmax = lambda m: float(np.nanmax([np.nan if v is None else v for v in m["rise_db"]]))
    cal = [r for r in J(cal_f) if r["exp"] == "E6ctrl"]
    thr = max(rmax(r["meta"]) for r in cal) + 1e-6
    out = []
    for exp in ("E6az", "E6tilt", "E6ctrl"):
        rr = [r for r in J(test_f) if r["exp"] == exp]
        if exp == "E6ctrl":
            k = sum(rmax(r["meta"]) > thr for r in rr)
            out.append({"detector": label, "exp": exp, "n": len(rr), "threshold_db": thr, "alarms": k, "ci": cp(k, len(rr))})
            continue
        cell = [rmax(r["meta"]) > thr and r["meta"]["top_cell"] == r["meta"]["true_cell"] for r in rr]
        full = [c and r["meta"].get("inferred_top") == {"az": r["meta"]["true_delta"].get("az", 0.0),
                                                       "tilt": r["meta"]["true_delta"].get("tilt", 0.0),
                                                       "p": r["meta"]["true_delta"].get("p", 0.0)} for c, r in zip(cell, rr)]
        st = np.array([r["results"]["stale (no trigger)"]["p50"] for r in rr])
        po = np.array([r["results"]["drift_blind_twin_top"]["p50"] if rmax(r["meta"]) > thr else s_
                       for r, s_ in zip(rr, st)])
        d = contrast(f"[drift {label}] {exp} policy vs stale", st, po, "city")
        out.append({"detector": label, "exp": exp, "n": len(rr), "threshold_db": thr, "right_cell": int(sum(cell)),
                    "ci": cp(int(sum(cell)), len(rr)), "full_vector": int(sum(full)), "stale": st.mean(),
                    "policy": po.mean(), "resurvey": np.mean([r["results"]["resurvey"]["p50"] for r in rr]),
                    "p": d["p_wilcoxon"]})
    return out


# ------------------------------------------------------------------ real E1 v5
REAL_M = ["stale", "uma_prior", "uma_prior_pseudo", "bkm_twin", "bkm_twin_pseudo", "bkm_twin_pseudo_min5",
          "bkm_twin_hmm", "bkm_twin_param", "bkm_twin_gnss10", "bkm_twin_gnss_all", "bkm_twin_pseudo_unet",
          "resurvey_fixed", "resurvey_aug"]
NN_M = ["nn_stale", "nn_ft_old_control", "nn_ft_regen", "nn_ft_resurvey"]


def real_load():
    recs = []
    for f in sorted(glob.glob(os.path.join(V5, "real", "E1real5_*.json"))):
        r = json.load(open(f))
        reg = f"{r['operator']}{os.path.basename(f).split('_')[1][:-1]}"     # e.g. file 1A -> region A1
        z = np.load(f[:-5] + ".npz")
        recs.append((reg, r, {k[4:]: z[k] for k in z.files if k.startswith("err_")},
                     {k[5:]: z[k] for k in z.files if k.startswith("mask_")}))
    return recs


def real_table(recs, area, methods, min_rep=50):
    """Per split: common-support p50/p95 over `methods`, availability and success rates on all
    queries of the area. Returns a DataFrame with one row per (split, method)."""
    rows = []
    for reg, r, E, M in recs:
        m = M[area]
        if m.sum() < min_rep or not all(k in E for k in methods):
            continue
        sub = {k: E[k][m] for k in methods}
        com = np.all([np.isfinite(v) for v in sub.values()], 0)
        if com.sum() < 10:
            continue
        for k, e in sub.items():
            rows.append({"region": reg, "site": f"{reg}:{r['enb']}", "test_day": r["test_day"], "method": k,
                         "p50c": np.median(e[com]), "p95c": np.percentile(e[com], 95), "n_common": int(com.sum()),
                         "avail": np.isfinite(e).mean(), "s100": np.mean(np.nan_to_num(e, nan=np.inf) <= 100),
                         "s250": np.mean(np.nan_to_num(e, nan=np.inf) <= 250), "n": int(len(e))})
    return pd.DataFrame(rows)


def real_contrast(df, a, b, name):
    """gain = a - b on site means (secondary) and region means (primary)."""
    site = df.groupby(["region", "site", "method"]).p50c.mean().unstack()
    reg = site.groupby(level=0).mean()
    gs = (site[a] - site[b]).values
    gr = (reg[a] - reg[b]).values
    d = contrast(name, site[a].values, site[b].values, "site",
                 {"regions": int(len(gr)), "region_mean_gain_m": float(np.mean(gr)),
                  "region_wins": int((gr > 0).sum()), "p_signflip_regions": signflip_p(gr)})
    return d


def real_analysis():
    recs = real_load()
    if not recs:
        return
    OUT["real_splits_total"] = len(recs)
    main = ["stale", "uma_prior", "bkm_twin", "resurvey_aug"]
    tabs = {}
    for area in ("affected", "all", "near_db", "affected_near"):
        df = real_table(recs, area, main)
        if df.empty:
            continue
        tabs[area] = df
        site = df.groupby(["region", "site", "method"])[["p50c", "p95c", "avail", "s100", "s250"]].mean()
        summ = site.groupby("method").mean()
        summ["sites"] = site.reset_index().groupby("method").site.nunique()
        summ["regions"] = site.reset_index().groupby("method").region.nunique()
        summ.round(4).to_csv(os.path.join(V5, f"real_E1_v5_{area}.csv"))
        OUT[f"real_{area}"] = summ.round(4).reset_index().to_dict("records")
        real_contrast(df, "stale", "bkm_twin", f"real[{area}] BKM twin vs stale (PRIMARY if affected)")
        real_contrast(df, "stale", "uma_prior", f"real[{area}] UMa prior vs stale")
        real_contrast(df, "uma_prior", "bkm_twin", f"real[{area}] BKM prior vs UMa prior (own areas)")
        # service metrics on all eligible queries, site-weighted
        for met in ("avail", "s100", "s250"):
            s_ = df.groupby(["site", "method"])[met].mean().unstack()
            contrast(f"real[{area}] {met}: BKM twin minus stale (negative = twin higher)",
                     s_["stale"].values, s_["bkm_twin"].values, "site")
    # eligibility curve (primary contrast)
    curve = []
    for mr in (25, 50, 100, 200):
        df = real_table(recs, "affected", main, min_rep=mr)
        if df.empty:
            continue
        site = df.groupby(["region", "site", "method"]).p50c.mean().unstack()
        g = site["stale"] - site["bkm_twin"]
        reg = g.groupby(level=0).mean()
        curve.append({"min_reports": mr, "sites": len(g), "regions": len(reg), "mean_gain": g.mean(),
                      "median_gain": g.median(), "p_site": exact_p(g.values), "p_regions": signflip_p(reg.values)})
    pd.DataFrame(curve).round(4).to_csv(os.path.join(V5, "real_eligibility_curve.csv"), index=False)
    OUT["real_eligibility_curve"] = curve
    # placement x budget arms vs twin alone (affected area, common support over these arms)
    arms = ["stale", "bkm_twin", "bkm_twin_pseudo", "bkm_twin_pseudo_min5", "bkm_twin_hmm", "bkm_twin_param",
            "bkm_twin_gnss10", "bkm_twin_gnss_all", "bkm_twin_pseudo_unet", "resurvey_fixed", "resurvey_aug"]
    df = real_table(recs, "affected", arms)
    if not df.empty:
        site = df.groupby(["region", "site", "method"])[["p50c", "avail"]].mean()
        site.groupby("method").mean().round(4).to_csv(os.path.join(V5, "real_learning_arms.csv"))
        OUT["real_learning_arms"] = site.groupby("method").mean().round(4).reset_index().to_dict("records")
        for m in arms[2:9]:
            real_contrast(df, "bkm_twin", m, f"real[affected] {m} vs twin only")
        real_contrast(df, "stale", "resurvey_fixed", "real[affected] fixed-grid labelled vs stale")
    # NN arms
    df = real_table(recs, "affected", ["stale", "bkm_twin"] + NN_M)
    if not df.empty:
        site = df.groupby(["region", "site", "method"]).p50c.mean()
        site.groupby("method").mean().round(3).to_csv(os.path.join(V5, "real_nn.csv"))
        OUT["real_nn"] = site.groupby("method").mean().round(3).to_dict()
        real_contrast(df, "nn_ft_old_control", "nn_ft_regen", "real[affected] NN regen vs NN equal-budget control")
        real_contrast(df, "nn_ft_regen", "bkm_twin", "real[affected] kNN twin vs NN regen")
    # fit counts (point vs HMM), per new cell and split, affected-eligible splits
    fc = {"point": [], "hmm": []}
    for reg, r, E, M in recs:
        if M["affected"].sum() >= 50:
            fc["point"] += list(r["fit_n_point"].values()); fc["hmm"] += list(r["fit_n_hmm"].values())
    OUT["real_fit_counts"] = {k: {"entries": len(v), "median": float(np.median(v)) if v else None,
                                   "zero": int(np.sum(np.array(v) == 0)), "ge5": int(np.sum(np.array(v) >= 5)),
                                   "ge20": int(np.sum(np.array(v) >= 20))} for k, v in fc.items()}
    OUT["real_regions_with_affected_sites"] = sorted({reg for reg, r, E, M in recs if M["affected"].sum() >= 50})
    OUT["real_test_days_used"] = sorted({r["test_day"] for reg, r, E, M in recs if M["affected"].sum() >= 50})


def e2():
    p = os.path.join(V5, "E2_real_v5.json")
    if not os.path.exists(p):
        return
    out = []
    for blk in json.load(open(p)):
        for r in blk["rows"]:
            row = {"region": blk["meta"].get("region_index"), "seed": r["seed"], "n_unlab": r["n_unlab"],
                   "n_test": r["n_test"], "site_estimated": r["site_estimated"],
                   "max_fit_n": max(r["fit_n_per_new_cell"].values()) if r["fit_n_per_new_cell"] else 0}
            for k, v in r["results"]["all"].items():
                row[f"{k}_p50"] = v["p50"]; row[f"{k}_avail"] = v.get("avail")
            out.append(row)
    t = pd.DataFrame(out)
    t.round(3).to_csv(os.path.join(V5, "E2_real_v5_splits.csv"), index=False)
    OUT["E2"] = t.round(3).to_dict("records")


def stress():
    out = []
    for f, lab in (("v5_main.json", "UMa truth"), ("v5_stress_sf25.json", "25 % steering-insensitive"),
                   ("v5_stress_sf50.json", "50 % steering-insensitive"), ("v5_stress_c231.json", "COST-231 truth")):
        if not os.path.exists(os.path.join(RES, f)):
            continue
        for exp in ("E1", "E4"):
            rr = [r for r in runs(f, exp) if r["seed"] <= 508]
            st, tp, rf = p50(rr, "stale"), p50(rr, "twin_pseudo"), p50(rr, "resurvey_full")
            d = contrast(f"[stress {lab}] {exp} twin+MDT vs stale (stressed-truth mask)", st, tp, "city")
            out.append({"truth": lab, "exp": exp, "cities": len(rr), "gain": (st - tp).mean(), "wins": d["wins"],
                        "p": d["p_wilcoxon"], "recovery": recovery(st, tp, rf)})
    p = os.path.join(V5, "factorial.jsonl")
    if os.path.exists(p):
        L = pd.DataFrame([json.loads(l) for l in open(p) if l.startswith("{")])
        L["cohort"] = np.where(L.seed >= 500, "500-508", "0-8")
        fac = L.groupby(["cohort", "area"]).agg(gain=("gain", "mean"), den=("den", "mean"), n=("seed", "count")).reset_index()
        fac.round(3).to_csv(os.path.join(V5, "stress_factorial.csv"), index=False)
        OUT["stress_factorial"] = fac.round(3).to_dict("records")
    pd.DataFrame(out).round(4).to_csv(os.path.join(V5, "stress.csv"), index=False)
    OUT["stress"] = out


if __name__ == "__main__":
    rows = []
    if os.path.exists(os.path.join(RES, "v5_main.json")):
        rows += sim("v5_main.json", "_v5", "main")
    if os.path.exists(os.path.join(RES, "v5_mixed.json")):
        rows += sim("v5_mixed.json", "_v5mix", "mixed")
        OUT["mixed_common_fix"] = mixed_common()
    if rows:
        pd.DataFrame(rows).round(4).to_csv(os.path.join(V5, "sim_v5.csv"), index=False)
    if os.path.exists(os.path.join(RES, "v5_e5.json")):
        rr = runs("v5_e5.json", "E5")
        st = p50(rr, "stale (no trigger)")
        isac = np.array([r["results"].get("isac_twin_pseudo", r["results"]["stale (no trigger)"])["p50"] for r in rr])
        contrast("[E5] ISAC-triggered twin+MDT (stale fallback) vs stale", st, isac, "city")
        OUT["E5"] = {"cities_with_rf_footprint": len(rr), "stale": st.mean(), "isac": isac.mean(),
                     "resurvey": p50(rr, "resurvey").mean(), "updates_made": int(sum("isac_twin_pseudo" in r["results"] for r in rr)),
                     "iou_below_0.2_all12": int(sum(r["meta"]["iou"] < 0.2 for r in J("v5_e5.json")))}
    OUT["drift"] = drift("v5_e6loo_cal.json", "v5_e6loo_test_merged.json", "LOO") + drift("v5_e6_cal.json", "v5_e6_test.json", "standard")
    stress(); real_analysis(); e2()
    C = pd.DataFrame(CONS)
    C.round(4).to_csv(os.path.join(V5, "paired_tests_v5.csv"), index=False)
    json.dump(OUT, open(os.path.join(V5, "summary_v5.json"), "w"), indent=1, default=float)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(C.round(3).to_string())
