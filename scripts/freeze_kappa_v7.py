"""v7: re-freeze the CAFU coverage threshold kappa0 on SIMULATED development cities 10-14 with MIXED test users
(40% indoor test users with device offsets, the same mix as the mixed test set).
Rule (written before the v7 dev sweep was run): minimise the mean, over dev cities and unlabelled-report volumes
(100, 300, 1000, 3000), of the E1 median error of cafu_k<k0>; exact ties -> smallest k0.
Disclosure: the decision to re-tune on mixed users was taken AFTER the v6 mixed test results were seen; the value
itself is chosen from development cities only. Test cities already contain every cafu_k<k0> arm (v6 runs), so the
test result for the chosen value is read, not re-run. Writes results/v7/kappa_mixed.json."""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
rows = []
for n in (100, 300, 1000, 3000):
    for r in json.load(open(os.path.join(R, f"v7_mixdev_n{n}.json"))):
        for k, v in r["results"].items():
            if k.startswith("cafu_k"):
                rows.append((n, r["seed"], float(k[6:]), v["p50"]))
ks = sorted({k for _, _, k, _ in rows})
table = {k: float(np.mean([p for _, _, kk, p in rows if kk == k])) for k in ks}
per_n = {n: {k: float(np.mean([p for nn, _, kk, p in rows if kk == k and nn == n])) for k in ks}
         for n in (100, 300, 1000, 3000)}
best = min(ks, key=lambda k: (round(table[k], 6), k))
out = {"kappa0": best, "mean_p50_by_kappa": table, "by_n": per_n, "n_runs": len(rows) // len(ks)}
os.makedirs(os.path.join(R, "v7"), exist_ok=True)
json.dump(out, open(os.path.join(R, "v7", "kappa_mixed.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
