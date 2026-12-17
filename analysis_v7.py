"""v7 analysis: CAFU with kappa0 re-frozen on MIXED-user development cities (results/v7/kappa_mixed.json).
Reads the v6 test runs, which already contain every cafu_k<k0> arm (SIMULATED), and the v6 Vienna per-split
files, which also contain every arm (REAL). Writes results/v7/summary_v7.json. No new test runs."""
import glob, json, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from analysis_v5 import signflip_p
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
V6, V7 = os.path.join(R, "v6"), os.path.join(R, "v7")
K0 = json.load(open(os.path.join(V7, "kappa_mixed.json")))["kappa0"]
KO = json.load(open(os.path.join(V6, "kappa.json")))["kappa0"]
CN, CO = f"cafu_k{K0:g}", f"cafu_k{KO:g}"          # new (mixed-tuned) and old (outdoor-tuned) policy
OUT = {"kappa0_mixed": K0, "kappa0_outdoor": KO}


def wx(a, b):
    d = np.asarray(a) - np.asarray(b)
    return 1.0 if np.allclose(d, 0) else float(wilcoxon(a, b, method="exact").pvalue)


def pair(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); g = b - a
    return {"mean_a": float(a.mean()), "mean_b": float(b.mean()), "gain_m": float(g.mean()),
            "wins": int((g > 0).sum()), "losses": int((g < 0).sum()), "ties": int((g == 0).sum()), "p": wx(a, b)}


def rows(fn):
    if fn == "mixed":
        out, seen = [], set()
        for p in sorted(glob.glob(os.path.join(R, "v6_mixed_part*.json"))):
            for r in json.load(open(p)):
                if (r["exp"], r["seed"]) not in seen:
                    seen.add((r["exp"], r["seed"])); out.append(r)
        return out
    return json.load(open(os.path.join(R, fn)))


ARMS = ["cm_delta", "twin", "twin_pseudo", "twin_pseudo_unet", CO, CN]
SET = [("E1, 3000 reports", "v6_main.json", "E1"), ("E1, 300 reports", "v6_n300.json", "E1"),
       ("E4", "v6_main.json", "E4"), ("E1, 40% indoor", "mixed", "E1"), ("E4, 40% indoor", "mixed", "E4")]
sim = {}
for lab, fn, exp in SET:
    rr = sorted([r for r in rows(fn) if r["exp"] == exp], key=lambda r: r["seed"])
    v = lambda a: [r["results"].get(a, r["results"]["twin_pseudo"])["p50"] for r in rr]
    m = {a: float(np.mean(v(a))) for a in ARMS + ["stale", "resurvey_full"]}
    best = min(m[a] for a in ARMS)
    sim[lab] = {"n": len(rr), "mean_p50": m, "gap": {a: m[a] - best for a in ARMS},
                "new_vs": {a: pair(v(CN), v(a)) for a in ARMS + ["stale", "resurvey_full"] if a != CN},
                "learned_share": float(np.mean([r["results"][CN]["p50"] != r["results"]["cafu_k1.01"]["p50"] for r in rr]))}
    if lab.startswith("E1, 3000") or lab.startswith("E1, 40"):
        sim[lab]["G_new"] = (m["stale"] - m[CN]) / (m["stale"] - m["resurvey_full"])
OUT["sim"] = sim
OUT["worst_gap_outdoor"] = {a: max(sim[s]["gap"][a] for s, _, _ in SET[:3]) for a in ARMS}
OUT["worst_gap_all"] = {a: max(sim[s]["gap"][a] for s, _, _ in SET) for a in ARMS}

# ---------------- real (Vienna), same protocol as analysis_v6: affected area, >= 50 test reports, common support
recs = []
for f in sorted(glob.glob(os.path.join(V6, "real", "E1real6_*.json"))):
    r = json.load(open(f)); reg = f"{r['operator']}{os.path.basename(f).split('_')[1][:-1]}"
    z = np.load(f[:-5] + ".npz")
    recs.append((reg, r, {k[4:]: z[k] for k in z.files if k.startswith("err_")}, z["mask_affected"]))
meth = ["stale", CO, CN]
tab = []
for reg, r, E, m in recs:
    if m.sum() < 50:
        continue
    sub = {k: E[k][m] for k in meth}; com = np.all([np.isfinite(v) for v in sub.values()], 0)
    if com.sum() < 10:
        continue
    for k, e in sub.items():
        tab.append({"region": reg, "site": f"{reg}:{r['enb']}", "method": k, "p50c": float(np.median(e[com])),
                    "avail": float(np.isfinite(e).mean())})
df = pd.DataFrame(tab)
site = df.groupby(["region", "site", "method"]).p50c.mean().unstack(); reg = site.groupby(level=0).mean()
OUT["real"] = {"n_sites": int(len(site)), "mean_p50": {k: float(site[k].mean()) for k in meth},
               "new_vs_old": pair(site[CN], site[CO]), "new_vs_stale": pair(site[CN], site["stale"]),
               "new_vs_stale_regions_p": float(signflip_p((reg["stale"] - reg[CN]).values)),
               "identical_to_old": bool(np.allclose(site[CN], site[CO]))}
os.makedirs(V7, exist_ok=True)
json.dump(OUT, open(os.path.join(V7, "summary_v7.json"), "w"), indent=1)
print(json.dumps({k: OUT[k] for k in ("kappa0_mixed", "worst_gap_outdoor", "worst_gap_all", "real")}, indent=1))
for s in sim:
    print(s, {a: round(x, 2) for a, x in sim[s]["mean_p50"].items()}, "learned", sim[s]["learned_share"])
    print("   vs:", {a: (round(d["gain_m"], 2), d["wins"], round(d["p"], 4)) for a, d in sim[s]["new_vs"].items()})

# ---------------- confirmation on FRESH simulated cities 600-611 (E1, kappa0 frozen before the run)
conf = {}
for lab, fn in (("outdoor", "v7_confirm_out.json"), ("mixed", "v7_confirm_mixed.json")):
    rr = sorted(json.load(open(os.path.join(R, fn))), key=lambda r: r["seed"])
    v = lambda a: [r["results"][a]["p50"] for r in rr]
    arms = ["stale", "cm_delta", "twin", "twin_pseudo", "twin_pseudo_unet", "cafu_k1.01", "resurvey_full"]
    m = {a: float(np.mean(v(a))) for a in arms + ["cafu"]}
    conf[lab] = {"n": len(rr), "mean_p50": m, "cafu_vs": {a: pair(v("cafu"), v(a)) for a in arms},
                 "learned_share": float(np.mean([r["results"]["cafu"]["p50"] != r["results"]["cafu_k1.01"]["p50"] for r in rr])),
                 "G": (m["stale"] - m["cafu"]) / (m["stale"] - m["resurvey_full"])}
OUT["confirm"] = conf
json.dump(OUT, open(os.path.join(V7, "summary_v7.json"), "w"), indent=1)
for lab in conf:
    print("confirm", lab, {a: round(x, 2) for a, x in conf[lab]["mean_p50"].items()}, "G", round(conf[lab]["G"], 3))
