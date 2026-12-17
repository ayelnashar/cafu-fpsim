"""Paper figures (IEEE Access): 300 DPI PNG, one file per figure, 3.5 in wide. Reads results/ (v5 + v6).
Run from anywhere: python paper/make_figures.py"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "results"); OUT = os.path.join(ROOT, "paper", "figs"); os.makedirs(OUT, exist_ok=True)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]
INK, INK2, GRID = "#191919", "#555555", "#e3e3e3"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 7, "text.color": "black", "axes.labelcolor": "black",
                     "axes.edgecolor": "black", "axes.linewidth": 0.8, "axes.spines.top": True, "axes.spines.right": True,
                     "xtick.color": "black", "ytick.color": "black", "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.top": True, "ytick.right": True, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
                     "axes.grid": True, "grid.color": "#bfbfbf", "grid.linewidth": 0.4, "grid.linestyle": ":",
                     "legend.frameon": True, "legend.edgecolor": "black", "legend.fancybox": False,
                     "legend.framealpha": 1.0, "patch.linewidth": 0.6, "savefig.facecolor": "white"})
W = 3.5
def save(fig, n):
    fig.savefig(os.path.join(OUT, n), dpi=600, bbox_inches="tight"); plt.close(fig)


from matplotlib.patches import Rectangle
V6 = f"{RES}/v6"
S7 = json.load(open(f"{RES}/v7/summary_v7.json")); CN = f"cafu_k{S7['kappa0_mixed']:g}"; CO = f"cafu_k{S7['kappa0_outdoor']:g}"
# ------------------------------------------------ Fig. 1: CAFU flow
fig = plt.figure(figsize=(W, 3.2)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 10); ax.set_ylim(0, 9.2); ax.axis("off")
def box(x, y, w, h, t, fc="white", fs=6.2, lw=0.7, ls="-"):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec="black", lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, linespacing=1.15)
def arr(x0, y0, x1, y1, txt=None, dx=0.12):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6.5, lw=0.7, color="black", shrinkA=0, shrinkB=0))
    if txt: ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2, txt, fontsize=5.6, va="center", ha="left" if dx >= 0 else "right")
X = [0.3, 2.75, 5.2, 7.65]; BW = 2.05
for x, t in zip(X, ["Old fingerprint\nDB (labelled)", "Configuration\nchange record", "3D building\nmodel", "Unlabelled UE\nreports (MDT)"]):
    box(x, 7.95, BW, 0.95, t, fc="#ededed")
BUS = 7.45
for x in X:
    ax.plot([x + BW / 2] * 2, [7.95, BUS], color="black", lw=0.7); ax.plot(x + BW / 2, BUS, "o", ms=2.2, color="black")
ax.plot([X[0] + BW / 2, X[3] + BW / 2], [BUS, BUS], color="black", lw=0.7)
arr(5.0, BUS, 5.0, 6.95)
box(0.3, 6.15, 9.4, 0.8, "For each changed cell $c$: which change type?", fc="#fbe3d3")
arr(2.5, 6.15, 2.5, 5.45, "reconfigured", dx=0.12); arr(7.2, 6.15, 7.2, 5.45, "new", dx=0.12)
box(0.3, 4.45, 4.4, 1.0, "Rule 1: raw configuration delta\n(keeps stored shadowing)", fc="#fbe3d3")
box(5.3, 4.45, 4.4, 1.0, "Rule 2: calibrated propagation model;\ncompute MDT coverage $\\kappa_c$", fc="#fbe3d3")
arr(6.3, 4.45, 6.3, 3.7, "$\\kappa_c \\geq \\kappa_0$", dx=-0.12); arr(8.7, 4.45, 8.7, 3.7, "$\\kappa_c < \\kappa_0$", dx=0.12)
box(5.3, 2.85, 1.95, 0.85, "Residual\nlearning", fc="#fbe3d3", fs=5.9)
box(7.75, 2.85, 1.95, 0.85, "Drive request\n(coverage gaps)", fc="#d8efe6", fs=5.9)
arr(2.5, 4.45, 2.5, 2.0); arr(6.3, 2.85, 6.3, 2.0); arr(8.7, 2.85, 8.7, 2.0)
box(0.3, 1.2, 9.4, 0.8, "Verification gate ($\\rho \\leq \\tau$) and installation of the updated DB", fc="white")
ax.text(5.0, 0.6, "Unreported faults: drift monitor $\\rightarrow$ estimated change $\\rightarrow$ Rule 1 path", ha="center", fontsize=5.8, style="italic")
save(fig, "fig1_framework.png")

# ------------------------------------------------ CDFs (simulated, cities 500-511): two panels, few curves
def cdf_panel(ax, exp, meth, tag):
    for m, (lab, col, ls, lw) in meth.items():
        e = np.concatenate([np.load(f"{RES}/{exp}_v6_seed{s}_errors.npz")[m] for s in range(500, 512)])
        e = np.sort(e[np.isfinite(e)])
        ax.plot(e, np.arange(1, len(e) + 1) / len(e), color=col, ls=ls, lw=lw, label=lab)
    ax.set_xlim(0, 100); ax.set_ylim(0, 1); ax.set_xlabel("Positioning error (m)"); ax.set_ylabel("Empirical CDF")
    ax.legend(loc="lower right", fontsize=6.3)
    ax.text(0.5, -0.36, tag, transform=ax.transAxes, ha="center", fontsize=8)
fig, axs = plt.subplots(2, 1, figsize=(W, 4.6))
cdf_panel(axs[0], "E1", {"stale": ("Stale DB", "#7f7f7f", ":", 1.1),
                         "cm_delta": ("Raw delta everywhere", C[3], "-.", 1.0),
                         "twin": ("Model everywhere", C[0], "--", 1.0),
                         "twin_pseudo_unet": ("Model + U-Net always", C[5], (0, (5, 1.5, 1, 1.5)), 1.0),
                         CN: ("CAFU (proposed)", "black", "-", 1.7),
                         "resurvey_full": ("Whole-grid re-survey", C[2], "-", 0.9)}, "(a) New site (E1)")
cdf_panel(axs[1], "E4", {"stale": ("Stale DB", "#7f7f7f", ":", 1.1),
                         "twin": ("Model everywhere", C[0], "--", 1.0),
                         CN: ("CAFU (proposed)", "black", "-", 1.7),
                         "resurvey_full": ("Whole-grid re-survey", C[2], "--", 1.0)}, "(b) Reconfiguration (E4)")
fig.subplots_adjust(hspace=0.55)
save(fig, "fig3_sim_cdf.png")

# ------------------------------------------------ Fig. 4: gap to the best label-free policy, five simulated settings
# (from analysis_v7.py -> results/v7/summary_v7.json; simulated data only)
SET = list(S7["sim"].keys()); XL = ["E1\n3000", "E1\n300", "E4", "E1\n3000", "E4"]
ARMS4 = [("cm_delta", "Raw delta everywhere", C[3], "s"), ("twin", "Model everywhere", C[0], "D"),
         ("twin_pseudo", "Model + GP always", C[4], "v"), ("twin_pseudo_unet", "Model + U-Net always", C[5], "^"),
         (CO, "CAFU, outdoor-tuned (never learns)", "white", "o"), (CN, "CAFU (proposed)", "black", "o")]
YMAX = 13.0
fig, ax = plt.subplots(figsize=(W, 2.6))
for j, (k, lab, col, mk) in enumerate(ARMS4):
    off = (j - 2.5) * 0.12
    for i, st in enumerate(SET):
        v = S7["sim"][st]["gap"][k]
        if v > YMAX:
            ax.plot(i + off, YMAX - 0.45, marker=mk, ms=4.2, color=col, mec="black", mew=0.4, zorder=4)
            ax.text(i + off, YMAX - 1.25, f"{v:.0f} m (off scale)", ha="center", va="top", fontsize=5.6, rotation=90)
        else:
            ax.plot(i + off, v, marker=mk, ms=4.2 if k != CN else 4.8, color=col, mec="black", mew=0.4, zorder=4,
                    ls="none", label=lab if i == 0 else None)
ax.axvline(2.5, color="black", lw=0.6)
ax.text(1.0, 1.02, "Outdoor test users", transform=ax.get_xaxis_transform(), ha="center", fontsize=7)
ax.text(3.5, 1.02, "40% indoor test users", transform=ax.get_xaxis_transform(), ha="center", fontsize=7)
ax.set_xticks(range(len(SET))); ax.set_xticklabels(XL, fontsize=7); ax.tick_params(axis="x", which="both", top=False)
ax.set_xlim(-0.5, len(SET) - 0.5); ax.set_ylim(-0.4, YMAX)
ax.set_ylabel("Gap to best label-free policy (m)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=6.2, ncol=2, handletextpad=0.3, borderpad=0.35, labelspacing=0.3, columnspacing=0.8)
save(fig, "fig4_sim_regret.png")

# ------------------------------------------------ learning gain vs coverage
kg = pd.read_csv(f"{V6}/kappa_vs_gain.csv")
fig, ax = plt.subplots(figsize=(W, 2.2))
for src, mk, col, lab in (("sim_dev", "o", C[0], "Simulated, development"), ("sim_test", "s", C[2], "Simulated, test"),
                          ("real", "^", C[1], "Vienna (real)")):
    q = kg[(kg.source == src) & np.isfinite(kg.gain_learning_m)]
    ax.scatter(q.kappa, -q.gain_learning_m, s=10, marker=mk, color=col, edgecolors="black", linewidths=0.3, label=lab, zorder=3)
ax.axhline(0, color="black", lw=0.6)
ax.axvline(S7["kappa0_mixed"], color="black", lw=0.7, ls="--")
ax.text(S7["kappa0_mixed"] + 0.02, 0.95, f"$\\kappa_0 = {S7['kappa0_mixed']:g}$", transform=ax.get_xaxis_transform(), fontsize=6.5, va="top")
ax.set_xlabel("Mean MDT coverage $\\kappa$ of the new cells"); ax.set_ylabel("Error change from learning (m)")
ax.set_xlim(-0.03, 1.03); ax.legend(loc="lower right", fontsize=6.3)
save(fig, "fig7_kappa_gain.png")

# ------------------------------------------------ real per-site (stale vs CAFU)
dm = pd.read_csv(f"{V6}/real_main.csv")
site = dm.groupby(["region", "site", "method"]).p50c.mean().unstack().sort_values("stale")
fig, ax = plt.subplots(figsize=(W, 3.0)); y = np.arange(len(site))
for yi, (_, r) in zip(y, site.iterrows()):
    ax.plot([r["cafu_k1.01"], r.stale], [yi, yi], color="#9a9a9a", lw=1.0, zorder=1)
ax.scatter(site.stale, y, s=12, color=C[0], label="Stale DB", zorder=3)
ax.scatter(site["cafu_k1.01"], y, s=12, color=C[1], label="CAFU", zorder=3)
ax.set_yticks(y); ax.set_yticklabels([i[1].replace(":", " : ") for i in site.index], fontsize=6.5); ax.tick_params(axis="y", which="both", right=False)
ax.set_xscale("log"); ax.set_xticks([80, 100, 150, 200, 300]); ax.set_xticklabels(["80", "100", "150", "200", "300"]); ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xlabel("Median error on common support (m)"); ax.set_ylabel("Region : hidden eNB ID"); ax.legend(loc="lower right")
save(fig, "fig5_real_sites.png")

# ------------------------------------------------ real service metrics incl. cell-ID
S6 = json.load(open(f"{V6}/summary_v6.json"))
T = S6["real_main"]["table"]; TC = S6["real_cellid"]["table"]
vals = {"Cell-ID": (TC["cellid"]["avail"], TC["cellid"]["s250"]), "Stale DB": (T["stale"]["avail"], T["stale"]["s250"]),
        "CAFU": (T["cafu_k1.01"]["avail"], T["cafu_k1.01"]["s250"])}
fig, ax = plt.subplots(figsize=(W, 2.1))
for i, (lab, v) in enumerate(vals.items()):
    xs = np.arange(2) + (i - 1) * 0.26
    ax.bar(xs, v, 0.24, color=["#9a9a9a", C[0], C[1]][i], edgecolor="black", linewidth=0.5, label=lab)
    for xi, vi in zip(xs, v):
        ax.text(xi, vi + 0.02, f"{vi:.2f}", ha="center", fontsize=6.8)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Availability", "Within 250 m (no fix = failure)"])
ax.set_ylim(0, 1.32); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_ylabel("Share of test reports"); ax.legend(ncol=3, loc="upper center")
save(fig, "fig6_real_service.png")

# ------------------------------------------------ real drive planning
D = S6["real_drive"]["means"]; kms = [0, 0.5, 1, 2, 4]
fig, ax = plt.subplots(figsize=(W, 2.3))
for key, mk, col, lab in (("cov", "o", C[1], "Coverage-gap roads (CAFU)"), ("twin", "s", C[0], "Predicted-change roads"),
                          ("rand", "D", C[2], "Random roads (mean of 5)")):
    ax.plot(kms, [D["model_fill"]] + [D[f"drive_{key}_{b:g}"] for b in kms[1:]], "-" + mk, ms=3, color=col, lw=1.0, label=lab)
ax.axhline(D["drive_all"], color="black", ls="--", lw=0.8, label=f"All update drives (median {S6['real_drive']['km_available_median']:.1f} km)")
ax.set_xlabel("Labelled driving budget (km)"); ax.set_ylabel("Median error, common support (m)")
ax.set_xticks(kms); ax.set_xticklabels(["0", "0.5", "1", "2", "4"]); ax.legend(loc="upper right", fontsize=6.2)
ax.set_ylim(140, 175)
save(fig, "fig8_real_drive.png")

# Fig. scenario (simulated city 500, E1): coverage of the new cells at 300 and 3000 unlabelled reports
import pickle
from matplotlib.lines import Line2D
sc = pickle.load(open(os.path.join(RES, "v6", "scenario_500.pkl"), "rb"))
fig, axs = plt.subplots(1, 2, figsize=(W, 2.05), sharey=True)
for ax, n in zip(axs, (300, 3000)):
    s = sc[n]; H = s["heights"]; ext = [0, H.shape[1] * s["res"], 0, H.shape[0] * s["res"]]
    ax.imshow(H > 0, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=3.2, interpolation="nearest")
    P = s["pts"]
    allS = np.unique(np.concatenate(list(s["service"].values())))
    ax.scatter(P[allS, 0], P[allS, 1], s=0.6, color="#f9c9a8", marker="s", linewidths=0, label="Service area")
    ax.scatter(s["pseudo"][:, 0], s["pseudo"][:, 1], s=1.2, color=C[0], linewidths=0, label="Placed MDT report")
    st_ = s["sites"]; old = st_[st_[:, 2] != s["new_site"]]; nw = st_[st_[:, 2] == s["new_site"]]
    ax.scatter(old[:, 0], old[:, 1], s=9, marker="^", color="black", linewidths=0, label="Existing site")
    ax.scatter(nw[:1, 0], nw[:1, 1], s=40, marker="*", color=C[1], edgecolors="black", linewidths=0.4, label="New site")
    k = np.mean([v[0] for v in s["kappa"].values()])
    ax.set_title(f"({'a' if n == 300 else 'b'}) {n} reports, mean $\\kappa$ = {k:.2f}", fontsize=7.5)
    ax.set_xlim(0, 1500); ax.set_ylim(0, 1500); ax.set_xticks([0, 500, 1000]); ax.set_yticks([0, 500, 1000, 1500])
    ax.grid(False); ax.set_xlabel("x (m)")
axs[0].set_ylabel("y (m)")
h = [Line2D([], [], marker="s", ls="", color="#f9c9a8", ms=4), Line2D([], [], marker="o", ls="", color=C[0], ms=2.5),
     Line2D([], [], marker="^", ls="", color="black", ms=3.5), Line2D([], [], marker="*", ls="", color=C[1], mec="black", ms=6)]
fig.legend(h, ["Service area of new cells", "Placed MDT report", "Existing site", "New site"], loc="lower center",
           ncol=2, fontsize=6.3, bbox_to_anchor=(0.5, -0.17))
fig.subplots_adjust(wspace=0.08)
save(fig, "fig2_scenario_sim.png")

# Fig. 4 stress
st = pd.read_csv(f"{RES}/v5/stress.csv"); fams = list(dict.fromkeys(st.truth))
fig, ax = plt.subplots(figsize=(W, 2.2)); x = np.arange(len(fams)); w = 0.36
for i, e in enumerate(["E1", "E4"]):
    v = [float(st[(st.truth == f) & (st.exp == e)].gain.iloc[0]) for f in fams]
    ax.bar(x + (i - 0.5) * w, v, w * 0.9, color=C[i], edgecolor="black", linewidth=0.5, label=e)
    for xi, vi in zip(x, v):
        ax.text(xi + (i - 0.5) * w, vi + 0.15, f"{vi:.1f}", ha="center", fontsize=6.8)
ax.set_xticks(x); ax.set_xticklabels(["UMa", "25%\ninsensitive", "50%\ninsensitive", "COST-231\nHata"])
ax.set_ylabel("Gain over stale DB (m)"); ax.set_ylim(0, 10); ax.legend(loc="upper center"); ax.axhline(0, color="black", lw=0.6)
save(fig, "fig_sim_stress.png")


print(sorted(os.listdir(OUT)))
