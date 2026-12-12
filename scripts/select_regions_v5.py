"""E1-real v5 regions (audit F04): chosen from HISTORICAL snapshot positions only. For each
operator, 2 x 2 km windows on a 500 m stride are ranked by the number of historical snapshots
(operator A: first 9 drive days; B, C: first 5); the top 4 non-overlapping windows with >= 1500
historical snapshots are kept. No later-day position, date, RSRP or method output is used."""
import json, os, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
warnings.filterwarnings("ignore")
from fpsim import vienna as V
root = sys.argv[1]; out = {}
for op, nh in (("A", 9), ("B", 5), ("C", 5)):
    d, ci = V.load_lte_scanner(root, op)
    d["day"] = pd.to_datetime(d.time).dt.normalize()
    hist = set(np.sort(d.day.unique())[:nh])
    g = d[d.day.isin(hist)].groupby("measurement_id").agg(x=("x", "first"), y=("y", "first"))
    cands = []
    for x0 in np.arange(g.x.min(), g.x.max(), 500.0):
        for y0 in np.arange(g.y.min(), g.y.max(), 500.0):
            n = int(((g.x >= x0) & (g.x < x0 + 2000) & (g.y >= y0) & (g.y < y0 + 2000)).sum())
            if n >= 1500:
                cands.append((n, float(x0), float(y0)))
    cands.sort(reverse=True); sel = []
    for c in cands:
        if all(abs(c[1] - s[1]) >= 2000 or abs(c[2] - s[2]) >= 2000 for s in sel):
            sel.append(c)
        if len(sel) == 4:
            break
    out[op] = [{"x0": c[1], "y0": c[2], "hist": c[0]} for c in sel]
    print(op, out[op], flush=True)
json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "v5", "regions_v5.json"), "w"), indent=1)
