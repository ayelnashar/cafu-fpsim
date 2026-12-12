"""Equivalence test (TOST, two one-sided paired t-tests) of the raw configuration delta against
the whole-grid labelled re-survey in simulated E4, cities 500-511. Margins declared here before
running: 1 m and 2 m on the mean per-city median error. Also an exact sign-flip version.
Writes results/v5/equivalence_e4.json"""
import itertools, json, os
import numpy as np
from scipy import stats
R = os.path.join(os.path.dirname(__file__), "..", "results")
rr = {r["seed"]: r["results"] for r in json.load(open(os.path.join(R, "v5_main.json"))) if r["exp"] == "E4"}
S = list(range(500, 512)); assert sorted(rr) == S
d = np.array([rr[s]["cm_delta"]["p50"] - rr[s]["resurvey_full"]["p50"] for s in S])
n, m, se = len(d), d.mean(), d.std(ddof=1) / np.sqrt(len(d))
out = {"n": n, "mean_diff_m": m, "sd_m": d.std(ddof=1), "ci90": [m - stats.t.ppf(0.95, n - 1) * se, m + stats.t.ppf(0.95, n - 1) * se]}
for M in (1.0, 2.0):
    p_lo = 1 - stats.t.cdf((m + M) / se, n - 1)     # H0: mean <= -M
    p_hi = stats.t.cdf((m - M) / se, n - 1)         # H0: mean >= +M
    # exact sign-flip TOST: shift by the margin and test one-sided
    def flip(x, sign):
        obs = x.mean(); c = 0
        for s in itertools.product([-1, 1], repeat=len(x)):
            v = (np.array(s) * x).mean()
            c += (v >= obs) if sign > 0 else (v <= obs)
        return c / 2 ** len(x)
    out[f"margin_{M:g}m"] = {"p_tost_t": max(p_lo, p_hi), "p_tost_signflip": max(flip(d + M, +1), flip(d - M, -1)),
                             "equivalent_at_0.05": bool(max(p_lo, p_hi) < 0.05)}
json.dump(out, open(os.path.join(R, "v5", "equivalence_e4.json"), "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
