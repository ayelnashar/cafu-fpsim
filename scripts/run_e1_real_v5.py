"""E1-real v5 (REAL Vienna data). Regions from scripts/select_regions_v5.py (historical positions
only). Usage: python scripts/run_e1_real_v5.py <dataset root> [operators, default ABC]"""
import json, os, sys, warnings
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
warnings.filterwarnings("ignore")
from fpsim import vienna as V
from fpsim.ai import ResUNet
root = sys.argv[1]; ops = sys.argv[2] if len(sys.argv) > 2 else "ABC"
bkm = os.path.join(root, "vienna_city_model", "bkm_complete_31287.tif")
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "v5", "real")
os.makedirs(OUT, exist_ok=True)
unet = ResUNet(); unet.load_state_dict(torch.load(os.path.join(OUT, "..", "..", "unet_pretrained.pt")))
regions = json.load(open(os.path.join(OUT, "..", "regions_v5.json")))
rev = len(sys.argv) > 3 and sys.argv[3] == "rev"       # second worker: same jobs, reverse order
for op in ops:
    regs = list(enumerate(regions[op]))
    for ri, r in (reversed(regs) if rev else regs):
        rows, meta = V.e1_real_v5(root, bkm, op, (r["x0"], r["y0"]), 9 if op == "A" else 5, unet=unet,
                                  out_dir=OUT, tag=f"E1real5_{ri}",
                                  log=lambda s: print(ri, s, flush=True))
        meta["region_index"] = ri
        json.dump({"meta": meta, "rows": rows}, open(os.path.join(OUT, f"E1_real_v5_{op}{ri}.json"), "w"),
                  indent=1, default=float)
        print("region", op, ri, "rows", len(rows), meta.get("skipped", ""), flush=True)
