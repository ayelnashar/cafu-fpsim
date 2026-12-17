"""Fig. 1: CAFU framework, IEEE single-column line art (3.5 in wide, text >= 7 pt at final size).
Writes paper/figs/fig1_framework.{png,pdf,eps}. Run: python paper/fig1_framework.py"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif"], "mathtext.fontset": "stix",
                     "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white"})

W, H = 3.5, 3.30
FS, FSS = 7.5, 7.0                      # body and small font sizes (pt at final size)
LW = 0.7
GREY, BLUE, ORANGE, GREEN = "#e6e6e6", "#dbe8f5", "#fde3cc", "#d5efe3"

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def box(x0, y0, x1, y1, title=None, body=None, fc="white", ls="-", lw=LW, bold_line=False):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.045",
                                fc=fc, ec="black", lw=1.0 if bold_line else lw, ls=ls, zorder=2))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if title and body:
        ax.text(cx, cy + 0.075, title, ha="center", va="center", fontsize=FS, weight="bold", zorder=3)
        ax.text(cx, cy - 0.085, body, ha="center", va="center", fontsize=FSS, zorder=3, linespacing=1.1)
    else:
        ax.text(cx, cy, title or body, ha="center", va="center", fontsize=FS, zorder=3, linespacing=1.1,
                weight="bold" if title else "normal")


def diamond(cx, cy, w, h, text, fc="white"):
    ax.add_patch(Polygon([(cx - w / 2, cy), (cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2)],
                         closed=True, fc=fc, ec="black", lw=LW, zorder=2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=FS, zorder=3, linespacing=1.05)


def line(pts, arrow=True, ls="-"):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color="black", lw=LW, ls=ls, zorder=1, solid_capstyle="butt")
    if arrow:
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        ax.annotate("", xy=(x1, y1), xytext=(x0 + 0.98 * (x1 - x0), y0 + 0.98 * (y1 - y0)),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.2", color="black", lw=LW,
                                    shrinkA=0, shrinkB=0), zorder=4)


def label(x, y, t, ha="left", va="center", style="italic"):
    ax.text(x, y, t, ha=ha, va=va, fontsize=FSS, style=style, zorder=3,
            bbox=dict(fc="white", ec="none", pad=0.6))


# ---------------- inputs (available after the change, no new position labels)
IX = [0.04, 0.905, 1.77, 2.635]; IW = 0.825; IY0, IY1 = 2.90, 3.27
for x, t in zip(IX, ["Old database\n(labeled)", "CM record\n(before/after)", "3D building\nmodel",
                     "MDT reports\n(unlabeled)"]):
    box(x, IY0, x + IW, IY1, body=t, fc=GREY)
BUS = 2.80
for x in IX:
    ax.plot([x + IW / 2] * 2, [IY0, BUS], color="black", lw=LW, zorder=1)
ax.plot([IX[0] + IW / 2, IX[3] + IW / 2], [BUS, BUS], color="black", lw=LW, zorder=1)

# ---------------- change type decision
DX, DY = 2.15, 2.47
line([(DX, BUS), (DX, DY + 0.22)])
diamond(DX, DY, 1.30, 0.44, "Change type\nof cell $c$?")
box(0.04, 2.29, 1.06, 2.65, body="Drift monitor\n(unreported faults)", ls=(0, (3, 1.6)))

# ---------------- Rule 1 (left) and Rule 2 (right)
R1 = (0.04, 1.58, 1.42, 2.04); R2 = (1.98, 1.58, 3.46, 2.04)
line([(DX - 0.65, DY), (1.24, DY), (1.24, R1[3])]); label(1.27, 2.19, "reconfigured")
line([(0.55, 2.29), (0.55, R1[3])], ls=(0, (3, 1.6))); ax.text(0.08, 2.17, "estimated\nchange", ha="left", va="center", fontsize=FSS, style="italic", linespacing=1.0)
line([(DX + 0.65, DY), (2.95, DY), (2.95, R2[3])]); label(2.98, 2.19, "new")
box(*R1, title="Rule 1, Eq. (5)", body="add CM gain and\npower change", fc=BLUE)
box(*R2, title="Rule 2, Eq. (6)", body="calibrated model; MDT\ncoverage $\\kappa_c$, Eq. (9)", fc=BLUE)

# ---------------- learning decision
KX, KY = 2.72, 1.26
line([(KX, R2[1]), (KX, KY + 0.20)])
diamond(KX, KY, 1.10, 0.40, "$\\kappa_c \\geq \\kappa_0$?")
LB = (1.98, 0.62, 3.46, 0.96)
line([(KX, KY - 0.20), (KX, LB[3])])
ax.text(KX + 0.05, 1.005, "yes", ha="left", va="center", fontsize=FSS, style="italic")
box(*LB, body="Residual learning\n(GP or U-Net)", fc=ORANGE)
DR = (0.42, 1.07, 1.72, 1.45)
line([(KX - 0.55, KY), (DR[2], KY)]); label(1.96, KY + 0.06, "no", ha="center", va="bottom")
box(*DR, title="Drive request, Eq. (11)", body="labeled drive if $B > 0$", fc=GREEN)

# ---------------- merge into verification gate
MB = 0.52
line([(0.22, R1[1]), (0.22, MB)], arrow=False)
line([(1.07, DR[1]), (1.07, MB)], arrow=False)
line([(KX, LB[1]), (KX, MB)], arrow=False)
ax.plot([0.22, KX], [MB, MB], color="black", lw=LW, zorder=1)
GB = (0.30, 0.03, 3.20, 0.40)
line([(1.75, MB), (1.75, GB[3])])
box(*GB, title="Verification gate, Eq. (12)", body="install updated DB if $\\rho \\leq \\tau$; else keep old DB",
    fc="white", bold_line=True)

for ext, kw in (("png", {"dpi": 600}), ("pdf", {}), ("eps", {})):
    fig.savefig(os.path.join(OUT, f"fig1_framework.{ext}"), **kw)
from PIL import Image  # IEEE: flatten to RGB, no alpha channel
png = os.path.join(OUT, "fig1_framework.png")
Image.open(png).convert("RGB").save(png, dpi=(600, 600))
print("saved")
