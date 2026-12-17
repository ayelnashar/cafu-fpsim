"""Gap to the best label-free policy ("regret") per simulated setting, from released v6 results.
regret(policy, setting) = mean over test cities of the policy's median error
                          - the lowest such mean among the five label-free policies in that setting.
Writes results/v6/regret.json. SIMULATED data only."""
import glob, json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
ARMS = ["cm_delta", "twin", "twin_pseudo", "twin_pseudo_unet", "cafu"]


def rows(fn):
    if fn == "mixed":
        out, seen = [], set()
        for p in sorted(glob.glob(os.path.join(R, "v6_mixed_part*.json"))):
            for r in json.load(open(p)):
                if (r["exp"], r["seed"]) not in seen:
                    seen.add((r["exp"], r["seed"])); out.append(r)
        return out
    return json.load(open(os.path.join(R, fn)))


SETTINGS = [("E1, 3000 reports", "v6_main.json", "E1"), ("E1, 300 reports", "v6_n300.json", "E1"),
            ("E4", "v6_main.json", "E4"), ("E1, 40% indoor", "mixed", "E1"), ("E4, 40% indoor", "mixed", "E4")]
out = {"settings": [s for s, _, _ in SETTINGS], "arms": ARMS, "mean_p50": {}, "regret": {}}
for lab, fn, exp in SETTINGS:
    rr = [r for r in rows(fn) if r["exp"] == exp]
    # in E4 no cell is new, so the learning arms reduce to the model (twin_pseudo); U-Net arm is absent there
    m = {a: float(np.mean([r["results"].get(a, r["results"]["twin_pseudo"])["p50"] for r in rr])) for a in ARMS}
    best = min(m.values())
    out["mean_p50"][lab] = m
    out["regret"][lab] = {a: v - best for a, v in m.items()}
out["worst_outdoor"] = {a: max(out["regret"][s][a] for s in out["settings"][:3]) for a in ARMS}
out["worst_all"] = {a: max(out["regret"][s][a] for s in out["settings"]) for a in ARMS}
json.dump(out, open(os.path.join(R, "v6", "regret.json"), "w"), indent=1)
print(json.dumps({k: out[k] for k in ("worst_outdoor", "worst_all")}, indent=1))
