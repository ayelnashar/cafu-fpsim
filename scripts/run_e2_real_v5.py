"""E2-real v5 (REAL Vienna data, newly observed eNB 17433) in each pre-registered operator-C
region. Usage: run_e2_real_v5.py <dataset root>"""
import json, os, sys, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
warnings.filterwarnings("ignore")
from fpsim import vienna as V
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "v5")
res = []
for ri, r in enumerate(json.load(open(os.path.join(OUT, "regions_v5.json")))["C"]):
    rows, meta = V.e2_real_v5(sys.argv[1], 17433, region=(r["x0"], r["y0"]), out_npz_dir=OUT, tag=f"E2real5_C{ri}")
    meta["region_index"] = ri
    print(meta)
    for row in rows:
        print(ri, row["seed"], row["n_unlab"], row["n_test"], row["site_estimated"], row["n_site_reports"],
              row["fit_n_per_new_cell"], {k: round(v["p50"], 1) for k, v in row["results"]["all"].items()})
    res.append({"meta": meta, "rows": rows})
json.dump(res, open(os.path.join(OUT, "E2_real_v5.json"), "w"), indent=1, default=float)
