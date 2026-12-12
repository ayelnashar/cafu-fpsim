"""v6 analysis: coverage-aware update policy (CAFU). Reads results/v6_*.json (SIMULATED) and
results/v6/real/E1real6_* (REAL Vienna). Writes results/v6/summary_v6.json and CSV tables."""
import glob, json, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from analysis_v5 import signflip_p

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
V6 = os.path.join(R, "v6")
OUT = {}


def wx(a, b):
    d = np.asarray(a) - np.asarray(b)
    if np.allclose(d, 0):
        return 1.0
    return float(wilcoxon(a, b, method="exact" if len(d) <= 25 else "auto").pvalue)


def pair(name, a, b, unit):
    a, b = np.asarray(a, float), np.asarray(b, float)
    g = b - a                                   # positive: a better (lower error) than b
    return {"name": name, "unit": unit, "n": int(len(a)), "mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "gain_m": float(g.mean()), "wins": int((g > 0).sum()), "losses": int((g < 0).sum()),
            "ties": int((g == 0).sum()), "p": wx(a, b)}


# ---------------------------------------------------------------- simulation
def sim(fn):
    if fn == "v6_mixed.json":                   # mixed-user run was split over three workers
        rows, seen = [], set()
        for p in sorted(glob.glob(os.path.join(R, "v6_mixed_part*.json"))):
            for r in json.load(open(p)):
                if (r["exp"], r["seed"]) not in seen:
                    seen.add((r["exp"], r["seed"])); rows.append(r)
        return rows
    return json.load(open(os.path.join(R, fn)))


ARMS = ["stale", "cellid", "uma", "cm_delta", "twin", "twin_pseudo", "twin_pseudo_unet", "sparse_gp_50lab",
        "cafu", "resurvey", "resurvey_full"]
sim_tab, sim_tests = {}, []
for fn, lab in [("v6_main.json", "main"), ("v6_n300.json", "n300"), ("v6_mixed.json", "mixed")]:
    rows = sim(fn) if (fn == "v6_mixed.json" or os.path.exists(os.path.join(R, fn))) else []
    if not rows:
        continue
    for exp in sorted({r["exp"] for r in rows}):
        rr = [r for r in rows if r["exp"] == exp]
        key = f"{lab}_{exp}"
        P = {a: np.array([r["results"][a]["p50"] for r in rr]) for a in ARMS if a in rr[0]["results"]}
        sim_tab[key] = {a: float(v.mean()) for a, v in P.items()}
        sim_tab[key]["n_cities"] = len(rr)
        if "cafu" in P:
            for b in ("stale", "twin", "cm_delta", "twin_pseudo", "twin_pseudo_unet", "resurvey_full", "cellid"):
                if b in P:
                    sim_tests.append({**pair(f"{key}: cafu vs {b}", P["cafu"], P[b], "city"), "set": key})
            fixed = [b for b in ("cm_delta", "twin", "twin_pseudo", "twin_pseudo_unet", "uma") if b in P]
            best = min(fixed, key=lambda b: P[b].mean())
            sim_tests.append({**pair(f"{key}: cafu vs best fixed label-free ({best})", P["cafu"], P[best], "city"),
                              "set": key, "best_fixed": best})
            rec = (P["stale"].mean() - P["cafu"].mean()) / (P["stale"].mean() - P["resurvey_full"].mean())
            sim_tab[key]["cafu_recovery"] = float(rec)
            if exp == "E1":
                k = [np.mean([v[0] for v in r["meta"]["diag"]["cafu"]["kappa"].values()]) for r in rr]
                sim_tab[key]["mean_kappa"] = float(np.mean(k))
            if exp == "E4":                         # TOST, 1 m margin, CAFU vs whole-grid re-survey
                d = P["cafu"] - P["resurvey_full"]
                from scipy import stats
                se = d.std(ddof=1) / np.sqrt(len(d)); t = stats.t.ppf(0.95, len(d) - 1)
                p_l = 1 - stats.t.cdf((d.mean() + 1.0) / se, len(d) - 1)
                p_u = stats.t.cdf((d.mean() - 1.0) / se, len(d) - 1)
                sim_tab[key]["tost"] = {"mean": float(d.mean()), "ci90": [float(d.mean() - t * se), float(d.mean() + t * se)],
                                        "p": float(max(p_l, p_u)), "min": float(d.min()), "max": float(d.max())}
OUT["sim_table"] = sim_tab
OUT["sim_tests"] = sim_tests

# learning gain versus coverage (dev + test, simulated): gain = p50(no learning) - p50(learning)
kap = []
for fn in glob.glob(os.path.join(R, "v6_dev_n*.json")) + [os.path.join(R, "v6_main.json"), os.path.join(R, "v6_n300.json")]:
    if not os.path.exists(fn):
        continue
    for r in json.load(open(fn)):
        if r["exp"] != "E1":
            continue
        k = np.mean([v[0] for v in r["meta"]["diag"]["cafu"]["kappa"].values()])
        kap.append({"source": "sim_dev" if "dev" in fn else "sim_test", "file": os.path.basename(fn), "seed": r["seed"],
                    "kappa": float(k), "gain_learning_m": r["results"]["cafu_k1.01"]["p50"] - r["results"]["cafu_k0"]["p50"]})

# ---------------------------------------------------------------- real
def real_load():
    recs = []
    for f in sorted(glob.glob(os.path.join(V6, "real", "E1real6_*.json"))):
        r = json.load(open(f))
        reg = f"{r['operator']}{os.path.basename(f).split('_')[1][:-1]}"
        z = np.load(f[:-5] + ".npz")
        recs.append((reg, r, {k[4:]: z[k] for k in z.files if k.startswith("err_")},
                     {k[5:]: z[k] for k in z.files if k.startswith("mask_")}))
    return recs


def real_table(recs, methods, area="affected", min_rep=50):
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
                         "p50c": float(np.median(e[com])), "n_common": int(com.sum()), "avail": float(np.isfinite(e).mean()),
                         "s100": float(np.mean(np.nan_to_num(e, nan=np.inf) <= 100)),
                         "s250": float(np.mean(np.nan_to_num(e, nan=np.inf) <= 250))})
    return pd.DataFrame(rows)


def contrast(df, a, b, name):
    site = df.groupby(["region", "site", "method"]).p50c.mean().unstack()
    reg = site.groupby(level=0).mean()
    d = pair(name, site[a].values, site[b].values, "site")
    gr = (reg[b] - reg[a]).values
    d.update({"regions": int(len(gr)), "region_gain_m": float(gr.mean()), "region_wins": int((gr > 0).sum()),
              "p_signflip_regions": float(signflip_p(gr))})
    return d


recs = real_load()
OUT["real_n_splits_total"] = len(recs)
for reg, r, E, M in recs:
    k = np.mean([v[0] for v in r["kappa"].values()]) if r["kappa"] else np.nan
    kap.append({"source": "real", "file": f"{reg}:{r['enb']}:{r['test_day']}", "seed": -1, "kappa": float(k),
                "gain_learning_m": float(np.nanmedian(E["model"][M["affected"]]) - np.nanmedian(E["learned"][M["affected"]]))
                if M["affected"].sum() >= 50 else np.nan})
pd.DataFrame(kap).to_csv(os.path.join(V6, "kappa_vs_gain.csv"), index=False)
OUT["kappa_real"] = {"median": float(np.nanmedian([x["kappa"] for x in kap if x["source"] == "real"])),
                     "max": float(np.nanmax([x["kappa"] for x in kap if x["source"] == "real"]))}

main = ["stale", "model", "learned", "cafu_k1.01"]
df = real_table(recs, main)
dc = real_table(recs, ["cafu_k1.01", "cellid"])          # cell-ID on its own common support
gc = dc.groupby(["site", "method"])[["p50c", "avail", "s100", "s250"]].mean().unstack()
OUT["real_cellid"] = {"n_sites": int(dc.site.nunique()),
                      "table": {m: {c: float(gc[c][m].mean()) for c in ("p50c", "avail", "s100", "s250")} for m in ("cafu_k1.01", "cellid")}}
df.to_csv(os.path.join(V6, "real_main.csv"), index=False)
g = df.groupby(["site", "method"])[["p50c", "avail", "s100", "s250"]].mean().unstack()
OUT["real_main"] = {"n_splits": int(df.groupby(["site", "test_day"]).ngroups), "n_sites": int(df.site.nunique()),
                    "n_regions": int(df.region.nunique()),
                    "table": {m: {c: float(g[c][m].mean()) for c in ("p50c", "avail", "s100", "s250")} for m in main}}
OUT["real_tests"] = [contrast(df, "cafu_k1.01", "stale", "CAFU vs stale"),
                     contrast(df, "cafu_k1.01", "learned", "CAFU vs always-learn"),
                     contrast(dc, "cafu_k1.01", "cellid", "CAFU vs cell-ID (own common support)")]
# drive planning
B = [0.5, 1, 2, 4]
drv = ["model_fill", "drive_all"] + [f"drive_{s}_{b:g}" for b in B for s in ("cov", "twin")] + \
      [f"drive_rand{k}_{b:g}" for b in B for k in range(5)]
recs_d = [(reg, r, E, M) for reg, r, E, M in recs if all(k in E for k in drv)]
dd = real_table(recs_d, drv)
dd.to_csv(os.path.join(V6, "real_drive.csv"), index=False)
site = dd.groupby(["region", "site", "method"]).p50c.mean().unstack()
for b in B:
    site[f"drive_rand_{b:g}"] = site[[f"drive_rand{k}_{b:g}" for k in range(5)]].mean(axis=1)
reg = site.groupby(level=0).mean()
drive = {"n_splits": int(dd.groupby(["site", "test_day"]).ngroups), "n_sites": int(dd.site.nunique()),
         "n_regions": int(dd.region.nunique()),
         "km_available_median": float(np.median([r["km_available"] for _, r, _, _ in recs_d])),
         "means": {c: float(site[c].mean()) for c in ["model_fill", "drive_all"] + [f"drive_{s}_{b:g}" for b in B for s in ("cov", "twin", "rand")]},
         "tests": []}
for b in B:
    for other in ("rand", "twin", "model_fill"):
        o = f"drive_{other}_{b:g}" if other != "model_fill" else "model_fill"
        a = f"drive_cov_{b:g}"
        gr = (reg[o] - reg[a]).values
        t = pair(f"cov {b:g} km vs {other}", site[a].values, site[o].values, "site")
        t.update({"region_gain_m": float(gr.mean()), "region_wins": int((gr > 0).sum()), "p_signflip_regions": float(signflip_p(gr))})
        drive["tests"].append(t)
OUT["real_drive"] = drive
json.dump(OUT, open(os.path.join(V6, "summary_v6.json"), "w"), indent=1, default=float)
print(json.dumps({k: OUT[k] for k in OUT if k not in ("sim_tests",)}, indent=1, default=float)[:6000])
for t in sim_tests:
    print(t["name"], round(t["gain_m"], 2), f"{t['wins']}/{t['losses']}/{t['ties']}", round(t["p"], 4))
