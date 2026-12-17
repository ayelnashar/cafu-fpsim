"""Fig. 1 (v4 design, after the author's sketch): CAFU framework as IEEE single-column vector line art.
3.5 in wide; all text >= 6.5 pt at final size; icons drawn as vector paths. Writes paper/figs/fig1_framework.{pdf,eps,png}.
Run: python paper/fig1_framework_v4.py"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse, Rectangle, Circle, Arc, Polygon
from PIL import Image

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans"], "mathtext.fontset": "stix",
                     "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white"})

W, H = 3.5, 3.30
NAVY, INK, BLUE, BLUEFILL, BLUELINE = "#0d2a47", "#0d2a47", "#1f5c99", "#e8f1fb", "#3b7bbf"
GREEN, GREENFILL, GREY, GREYFILL, GREYLINE = "#0b6e52", "#e3f4ec", "#5d6d7c", "#eef2f5", "#8797a6"
LW = 0.75

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off"); ax.set_aspect("equal")
fig.canvas.draw(); REN = fig.canvas.get_renderer()


def rbox(x0, y0, x1, y1, fc, ec, lw=LW, ls="-", r=0.05, z=2):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def text(x, y, s, size, color=INK, weight="normal", maxw=None, ha="center", va="center", z=5, ls=1.12):
    """Place text; shrink it (never below 6.5 pt) until it fits in maxw inches."""
    while True:
        t = ax.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va=va, zorder=z, linespacing=ls)
        if maxw is None:
            return t
        wpx = t.get_window_extent(renderer=REN).width
        if wpx / fig.dpi <= maxw or size <= 6.5:
            return t
        t.remove(); size -= 0.1


def arrow(x0, y0, x1, y1, color=INK, ls="-", lw=LW):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=4,
                arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.2", color=color, lw=lw, ls=ls,
                                shrinkA=0, shrinkB=0))


def seg(pts, color=INK, lw=LW, ls="-", z=3):
    xs, ys = zip(*pts); ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt")


# ---------------- vector icons (size ~0.2 in)
def icon_db(cx, cy, s=0.1):
    for k in range(3):
        y = cy + s * 0.75 - k * s * 0.55
        ax.add_patch(Arc((cx, y - s * 0.55), 1.4 * s, 0.5 * s, theta1=180, theta2=360, color=INK, lw=1.0, zorder=5))
    ax.add_patch(Ellipse((cx, cy + s * 0.75), 1.4 * s, 0.5 * s, fc="#c7dcf0", ec=INK, lw=1.0, zorder=5))
    seg([(cx - 0.7 * s, cy + 0.75 * s), (cx - 0.7 * s, cy - 0.9 * s)], lw=1.0, z=7)
    seg([(cx + 0.7 * s, cy + 0.75 * s), (cx + 0.7 * s, cy - 0.9 * s)], lw=1.0, z=7)


def icon_sliders(cx, cy, s=0.1):
    for k, p in enumerate((-0.3, 0.3, -0.1)):
        y = cy + s * 0.6 - k * s * 0.6
        seg([(cx - 0.8 * s, y), (cx + 0.8 * s, y)], lw=1.1, z=7)
        ax.add_patch(Circle((cx + p * s * 1.6, y), 0.16 * s, fc="white", ec=INK, lw=1.0, zorder=6))


def icon_building(cx, cy, s=0.1):
    ax.add_patch(Polygon([(cx - 0.75 * s, cy - 0.85 * s), (cx - 0.75 * s, cy + 0.6 * s), (cx - 0.2 * s, cy + 0.85 * s),
                          (cx + 0.2 * s, cy + 0.6 * s), (cx + 0.2 * s, cy - 0.85 * s)], closed=True,
                         fc="white", ec=INK, lw=1.0, zorder=5))
    ax.add_patch(Rectangle((cx + 0.2 * s, cy - 0.85 * s), 0.55 * s, 0.95 * s, fc="white", ec=INK, lw=1.0, zorder=5))
    for k in range(4):
        y = cy + 0.4 * s - k * 0.35 * s
        seg([(cx - 0.55 * s, y), (cx - 0.05 * s, y + 0.08 * s)], lw=0.8, z=7)
    for k in range(2):
        y = cy - 0.1 * s - k * 0.35 * s
        seg([(cx + 0.35 * s, y), (cx + 0.6 * s, y)], lw=0.8, z=7)
    seg([(cx - 0.95 * s, cy - 0.85 * s), (cx + 0.95 * s, cy - 0.85 * s)], lw=1.1, z=7)


def icon_phone(cx, cy, s=0.1):
    ax.add_patch(FancyBboxPatch((cx - 0.45 * s, cy - 0.85 * s), 0.7 * s, 1.6 * s,
                                boxstyle=f"round,pad=0,rounding_size={0.15 * s}", fc="white", ec=INK, lw=1.0, zorder=5))
    seg([(cx - 0.2 * s, cy + 0.55 * s), (cx, cy + 0.55 * s)], lw=0.9, z=7)
    seg([(cx - 0.2 * s, cy - 0.65 * s), (cx, cy - 0.65 * s)], lw=0.9, z=7)
    for r in (0.3, 0.55):
        ax.add_patch(Arc((cx + 0.45 * s, cy + 0.7 * s), 2 * r * s, 2 * r * s, theta1=0, theta2=90, color=INK, lw=1.0, zorder=5))
    ax.add_patch(Circle((cx + 0.45 * s, cy + 0.7 * s), 0.07 * s, color=INK, zorder=5))


# ---------------- inputs
IX = [0.03, 0.905, 1.78, 2.655]; IW = 0.815; IY0, IY1 = 2.66, 3.27
labels = ["Old fingerprint\nDB (labeled)", "Configuration\nchange record", "3D building\nmodel", "Unlabeled UE\nreports (MDT)"]
for x, lab, ic in zip(IX, labels, (icon_db, icon_sliders, icon_building, icon_phone)):
    rbox(x, IY0, x + IW, IY1, GREYFILL, GREYLINE)
    ic(x + IW / 2, IY1 - 0.16, s=0.115)
    text(x + IW / 2, IY0 + 0.155, lab, 7.2, maxw=IW - 0.06)
BUS = 2.56
for x in IX:
    seg([(x + IW / 2, IY0), (x + IW / 2, BUS)])
    ax.add_patch(Circle((x + IW / 2, BUS), 0.018, color=INK, zorder=4))
seg([(IX[0] + IW / 2, BUS), (IX[3] + IW / 2, BUS)])
CB = (0.03, 2.22, 3.47, 2.45)
arrow(W / 2, BUS, W / 2, CB[3])
rbox(*CB, NAVY, NAVY, r=0.04)
text(W / 2, (CB[1] + CB[3]) / 2, "Classify the change for each cell $c$", 8.0, color="white", weight="bold")

# ---------------- Rule 1 and Rule 2
R1 = (0.03, 1.44, 1.52, 2.10); R2 = (1.60, 1.44, 3.47, 2.10)
arrow(0.78, CB[1], 0.78, R1[3]); arrow(2.535, CB[1], 2.535, R2[3])
for (x0, y0, x1, y1), title, body in (
        (R1, "Rule 1 \u00b7 Reconfigured cell", "Add the antenna gain and\npower changes, Eq. (5).\nKeep stored shadowing."),
        (R2, "Rule 2 \u00b7 New cell", "Predict RSRP with the calibrated\nmodel, Eq. (6). Compute MDT\ncoverage $\\kappa_c$, Eq. (9).")):
    rbox(x0, y0, x1, y1, BLUEFILL, BLUELINE)
    text((x0 + x1) / 2, y1 - 0.095, title, 7.6, color=BLUE, weight="bold", maxw=x1 - x0 - 0.08)
    seg([(x0 + 0.06, y1 - 0.18), (x1 - 0.06, y1 - 0.18)], color="#a9c7e6", lw=0.6)
    text((x0 + x1) / 2, (y0 + y1 - 0.18) / 2, body, 6.9, maxw=x1 - x0 - 0.08)

# ---------------- unreported faults (feeds Rule 1)
UF = (0.03, 0.73, 1.10, 1.24)
rbox(*UF, "#f7f9fa", GREYLINE, ls=(0, (3, 1.8)))
text((UF[0] + UF[2]) / 2, UF[3] - 0.10, "Unreported faults", 7.2, weight="bold", maxw=UF[2] - UF[0] - 0.06)
text((UF[0] + UF[2]) / 2, UF[1] + 0.17, "Detect drift and\nestimate the change.", 6.9, maxw=UF[2] - UF[0] - 0.06)
seg([(0.55, UF[3]), (0.55, R1[1] - 0.06)], color=GREY, ls=(0, (3, 1.8))); arrow(0.55, R1[1] - 0.07, 0.55, R1[1], color=GREY)

# ---------------- learning or drive (from Rule 2)
LB = (1.60, 0.73, 2.50, 1.06); DB = (2.57, 0.73, 3.47, 1.06)
for bx, lab in ((LB, "$\\kappa_c \\geq \\kappa_0$"), (DB, "$\\kappa_c < \\kappa_0$")):
    cx = (bx[0] + bx[2]) / 2
    seg([(cx, R2[1]), (cx, 1.31)])
    text(cx, 1.235, lab, 8.0)
    arrow(cx, 1.16, cx, bx[3])
rbox(*LB, BLUEFILL, BLUELINE)
text((LB[0] + LB[2]) / 2, (LB[1] + LB[3]) / 2, "Learn and add\nthe residual", 7.2, color=BLUE, weight="bold",
     maxw=LB[2] - LB[0] - 0.06)
rbox(*DB, GREENFILL, GREEN)
text((DB[0] + DB[2]) / 2, DB[3] - 0.11, "Request a drive", 7.2, color=GREEN, weight="bold", maxw=DB[2] - DB[0] - 0.06)
text((DB[0] + DB[2]) / 2, DB[1] + 0.09, "if $B > 0$, Eq. (11)", 6.9, color=GREEN, maxw=DB[2] - DB[0] - 0.06)

# ---------------- verification gate
GH = (0.03, 0.40, 3.47, 0.60); GB = (0.03, 0.03, 3.47, 0.60)
for x, y0 in ((1.40, R1[1]), ((LB[0] + LB[2]) / 2, LB[1]), ((DB[0] + DB[2]) / 2, DB[1])):
    arrow(x, y0, x, GH[3])
rbox(*GB, "white", NAVY, lw=1.0)
rbox(*GH, NAVY, NAVY, r=0.04)
ax.add_patch(Rectangle((GH[0], GH[1]), GH[2] - GH[0], 0.05, fc=NAVY, ec="none", zorder=2))
text(W / 2, (GH[1] + GH[3]) / 2, "Verification gate on held-out reports, Eq. (12)", 7.6, color="white", weight="bold",
     maxw=GH[2] - GH[0] - 0.1)
seg([(W / 2, 0.08), (W / 2, 0.35)], color=GREYLINE, lw=0.8)
text(0.90, 0.215, "$\\rho \\leq \\tau$:  Install the updated DB", 7.4, weight="bold", maxw=1.6)
text(2.60, 0.215, "$\\rho > \\tau$:  Keep the old DB", 7.4, weight="bold", maxw=1.6)

for ext, kw in (("pdf", {}), ("eps", {}), ("png", {"dpi": 600})):
    fig.savefig(os.path.join(OUT, f"fig1_framework.{ext}"), **kw)
png = os.path.join(OUT, "fig1_framework.png")
Image.open(png).convert("RGB").save(png, dpi=(600, 600))
print("saved")
