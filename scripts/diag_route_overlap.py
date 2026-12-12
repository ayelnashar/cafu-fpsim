"""Diagnostic (uses GPS of update and test reports; never fed to a method): for each E1-real v5
split, the share of affected-area test reports within 60 m (the GP length scale) of an update
report that hears a hidden-eNB cell. Writes results/v5/route_overlap.csv."""
import glob, json, os, sys, warnings
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
warnings.filterwarnings("ignore")
from fpsim import vienna as V
root = sys.argv[1]
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "v5")
regions = json.load(open(os.path.join(OUT, "regions_v5.json")))
rows = []
for f in sorted(glob.glob(os.path.join(OUT, "real", "E1_real_v5_*.json"))):
    blk = json.load(open(f)); m = blk["meta"]
    if not blk["rows"]:
        continue
    op = m["operator"]; x0, y0 = m["region_origin"]
    d, ci = V.load_lte_scanner(root, op)
    st = V.build_matrix(d, ci, x0, y0, 2000.0, res_m=20.0, min_det=50, vocab_days=np.array(m["hist_days"], dtype="datetime64[ns]"))
    sday = pd.to_datetime(st.snaps.time).dt.normalize().dt.strftime("%Y-%m-%d").values
    pts = st.snaps[["x", "y"]].values
    for r in blk["rows"]:
        new = np.where(st.cells.enb_id.values == r["enb"])[0]
        site = st.cells.loc[new, ["x", "y"]].mean().values
        iu = np.where(np.isin(sday, r["update_days"]))[0]
        it = np.where(sday == r["test_day"])[0]
        hear = iu[np.isfinite(st.R[iu][:, new]).any(1)]
        te = it[np.hypot(*(pts[it] - site).T) <= 600]
        if len(te) == 0:
            continue
        cov = (cKDTree(pts[hear]).query(pts[te])[0] <= 60).mean() if len(hear) else 0.0
        rows.append({"region": f"{op}{m['region_index']}", "enb": r["enb"], "test_day": r["test_day"],
                     "n_update_hearing_new": int(len(hear)), "n_test_affected": int(len(te)), "share_within_60m": float(cov)})
    print(f, len(rows), flush=True)
t = pd.DataFrame(rows); t.to_csv(os.path.join(OUT, "route_overlap.csv"), index=False)
e = t[t.n_test_affected >= 50]
print(e.describe().round(3).to_string())
