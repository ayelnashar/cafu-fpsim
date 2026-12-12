"""Freeze the CAFU coverage threshold kappa0 on SIMULATED development cities 10-14 only.
Rule (fixed before any test run): minimise the mean, over dev cities and unlabelled-report volumes
(100, 300, 1000, 3000), of the median error of cafu_k<k0> in E1; exact ties -> smallest k0.
Writes results/v6/kappa.json."""
import glob, json, os
import numpy as np
R = os.path.join(os.path.dirname(__file__), "..", "results")
rows = []
for n in (100, 300, 1000, 3000):
    for r in json.load(open(os.path.join(R, f"v6_dev_n{n}.json"))):
        for k, v in r["results"].items():
            if k.startswith("cafu_k"):
                rows.append((n, r["seed"], float(k[6:]), v["p50"]))
ks = sorted({k for _, _, k, _ in rows})
table = {k: float(np.mean([p for _, _, kk, p in rows if kk == k])) for k in ks}
per_n = {n: {k: float(np.mean([p for nn, _, kk, p in rows if kk == k and nn == n])) for k in ks}
         for n in (100, 300, 1000, 3000)}
best = min(ks, key=lambda k: (round(table[k], 6), k))
out = {"kappa0": best, "mean_p50_by_kappa": table, "by_n": per_n, "n_runs": len(rows) // len(ks)}
os.makedirs(os.path.join(R, "v6"), exist_ok=True)
json.dump(out, open(os.path.join(R, "v6", "kappa.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
