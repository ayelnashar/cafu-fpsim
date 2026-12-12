"""Freeze the verification-gate threshold (v5, audit F03). Prespecified rule: on the
development cities (v5_dev.json, seeds 10-14, E1 and E4, true affected area), use ONLY the
deployed candidate (twin + MDT, key 'twin_pseudo'); its consistency ratio = consistency of the
candidate / consistency of the stale DB. Choose the threshold t that maximises the total p50 gain
over stale of the policy "install if ratio <= t, else keep stale"; ties -> smallest t.
Writes results/v5/gate.json, read by the runner (FPSIM_CFG), analysis and checker."""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(__file__), "..", "results")
rows = [r for r in json.load(open(os.path.join(R, "v5_dev.json"))) if r["results"]]
c = []
for r in rows:
    tp, st = r["results"]["twin_pseudo"], r["results"]["stale"]
    c.append((tp["consistency_db"] / st["consistency_db"], st["p50"] - tp["p50"], r["exp"], r["seed"]))
cands = sorted({0.0} | {x[0] for x in c})
score = [(sum(g for q, g, *_ in c if q <= t), t) for t in cands]
best = max(s for s, _ in score)
t = min(t for s, t in score if s == best)
out = {"gate_ratio": float(t), "dev_total_gain_m": float(best), "rows": len(c),
       "accepted_dev": int(sum(q <= t for q, *_ in c)),
       "rule": "twin_pseudo rows only, maximise total p50 gain over stale, ties -> smallest",
       "dev_rows": [{"exp": e, "seed": s, "ratio": q, "gain_m": g} for q, g, e, s in c]}
json.dump(out, open(os.path.join(R, "v5", "gate.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "dev_rows"}))
