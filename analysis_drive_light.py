"""Site-level summary of the drive-test-light experiment (results/v5/drive_light.csv).
Random arms are averaged over draws within a split; splits averaged within a site; sites averaged.
Region sign-flip test on region means. Writes results/v5/drive_light_summary.csv."""
import itertools, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "v5")
d = pd.read_csv(os.path.join(R, "drive_light.csv"))
d["kind"] = d.arm.str.replace(r"\d+$", "", regex=True).str.replace(r"\d*_[\d.]+$", "", regex=True)
d["kind"] = np.where(d.arm.str.startswith("random"), "random", np.where(d.arm.str.startswith("guided"), "guided", d.arm))
d["B"] = d.arm.str.extract(r"_(\d+\.?\d*)$")[0].astype(float)
key = ["region", "site", "test_day"]
def flip(g):
    g = np.asarray(g); obs = abs(g.mean())
    return sum(abs((np.array(s) * g).mean()) >= obs - 1e-12 for s in itertools.product([-1, 1], repeat=len(g))) / 2 ** len(g)
def pw(g):
    g = np.asarray(g); g = g[g != 0]
    return float(wilcoxon(g, method="exact").pvalue) if len(g) else np.nan
rows = []
fixed = d[d.arm.isin(["stale", "twin_only", "all_update_labelled"])]
sp = fixed.pivot_table(index=key, columns="arm", values=["p50c", "avail", "s250"])
site = sp.groupby(level=[0, 1]).mean()
for a in ["stale", "twin_only", "all_update_labelled"]:
    rows.append({"arm": a, "budget_km": {"stale": 0, "twin_only": 0}.get(a, np.nan), "splits": len(sp), "sites": len(site),
                 "p50": site[("p50c", a)].mean(), "avail": site[("avail", a)].mean(), "s250": site[("s250", a)].mean()})
g = site[("p50c", "twin_only")] - site[("p50c", "all_update_labelled")]
reg = g.groupby(level=0).mean()
rows.append({"arm": "all labelled update data minus twin (gain)", "p50": g.mean(), "wins": int((g > 0).sum()),
             "sites": len(g), "p_site": pw(g), "p_region": flip(reg)})
for B in sorted(d.B.dropna().unique()):
    sub = d[d.B == B]
    pv = sub.groupby(key + ["kind"]).p50c.mean().unstack()
    ok = pv.index
    tw = sp.loc[ok][("p50c", "twin_only")]
    s_ = pd.concat([pv, tw.rename("twin")], axis=1).groupby(level=[0, 1]).mean()
    gg = s_["random"] - s_["guided"]
    rows.append({"arm": f"budget {B:g} km", "budget_km": B, "splits": len(pv), "sites": len(s_),
                 "guided": s_["guided"].mean(), "random": s_["random"].mean(), "twin_same_splits": s_["twin"].mean(),
                 "guided_minus_twin_gain": (s_["twin"] - s_["guided"]).mean(), "guided_better_than_random_sites": int((gg > 0).sum()),
                 "p_guided_vs_random_site": pw(gg)})
t = pd.DataFrame(rows)
t.round(4).to_csv(os.path.join(R, "drive_light_summary.csv"), index=False)
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(t.round(3).to_string())
print("km available per split: median", d.groupby(key).km_available.first().median().round(1),
      "range", d.groupby(key).km_available.first().min().round(1), d.groupby(key).km_available.first().max().round(1))
