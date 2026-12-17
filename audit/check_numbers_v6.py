"""Every decimal number in the v6 manuscript text must match (after rounding to its printed precision)
a value in the v6/v5 result files. Prints unmatched numbers for manual review."""
import glob, json, os, re, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "paper"))
import content as C
def flat(b):
    out = []
    for x in b[1:]:
        if isinstance(x, (list, tuple)):
            for y in x:
                out += flat((None, y)) if isinstance(y, (list, tuple)) else [str(y)]
        elif x is not None:
            out.append(str(x))
    return out
txt = C.ABSTRACT + " " + " ".join(" ".join(flat(b)) for b in C.B)
txt = txt.replace("−", "-")
nums = sorted(set(re.findall(r"(?<![\w.])(\d+\.\d+)", txt)), key=float)
vals = []
R = os.path.join(ROOT, "results")
for f in glob.glob(f"{R}/v7/*.json") + glob.glob(f"{R}/v6/*.json") + glob.glob(f"{R}/v6/*.csv") + glob.glob(f"{R}/v5/*.csv") + glob.glob(f"{R}/v5/*.json"):
    for x in re.findall(r"-?\d+\.\d+(?:e-?\d+)?", open(f).read()):
        try: vals.append(abs(float(x)))
        except ValueError: pass
vals = np.array(vals)
miss = []
for n in nums:
    d = len(n.split(".")[1]); v = float(n)
    if not (np.abs(np.round(vals, d) - v) < 1e-9).any() and not (np.abs(np.round(vals * 100, d) - v) < 1e-9).any():
        miss.append(n)
print(len(nums), "decimal numbers checked; unmatched:", miss)
