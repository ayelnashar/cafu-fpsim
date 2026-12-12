"""Pretrain the U-Net map correction on SIMULATED cities (seeds 100-119), disjoint from the
evaluation cities (seeds 0-14).  Saves results/unet_pretrained.pt and a validation report on
held-out simulated cities (seeds 120-123)."""
import json, os, sys, time, warnings
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
warnings.filterwarnings("ignore")
from fpsim.ai import make_pretrain_set, train_unet, unet_inputs, unet_predict, _sparse_obs
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
t = time.time()
train = make_pretrain_set(range(100, 120)); print("train maps", len(train), round(time.time() - t), "s", flush=True)
val = make_pretrain_set(range(120, 124)); print("val maps", len(val), flush=True)
model = train_unet(train, epochs=int(os.environ.get("EPOCHS", 30)), log=lambda s: print(s, flush=True))
torch.save(model.state_dict(), os.path.join(OUT, "unet_pretrained.pt"))
# validation: residual RMSE on street pixels, twin-only vs U-Net, with 50 / 200 sparse obs
rng = np.random.default_rng(7); rep = {}
for k in (50, 200):
    e0, e1 = [], []
    for pred, H, tgt, mask in val:
        pred, H, tgt = pred.astype(np.float32), H.astype(np.float32), tgt.astype(np.float32)
        sv, sm = _sparse_obs(tgt, mask, rng, k_range=(k, k + 1))
        c = unet_predict(model, unet_inputs(pred, H, sv, sm))
        e0.append(tgt[mask]); e1.append((tgt - c)[mask])
    rep[f"k{k}"] = {"twin_rmse_db": float(np.sqrt(np.mean(np.concatenate(e0) ** 2))),
                    "unet_rmse_db": float(np.sqrt(np.mean(np.concatenate(e1) ** 2)))}
print(rep); json.dump(rep, open(os.path.join(OUT, "unet_validation.json"), "w"), indent=1)
