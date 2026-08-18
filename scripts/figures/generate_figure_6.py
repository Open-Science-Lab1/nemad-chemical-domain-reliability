#!/usr/bin/env python3
"""Figure 6: empirical 90% interval coverage by regime and interval method.
Values are from a single representative repeat."""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

# 90% coverage (representative repeat)
COV = {
 "TC": {
   "Raw ensemble":     {"R0":0.5551,"R1G":0.4674,"R1D":0.4024},
   "Global conformal": {"R0":0.8943,"R1G":0.8330,"R1D":0.7319},
   "Scaled conformal": {"R0":0.8947,"R1G":0.8170,"R1D":0.7453},
 },
 "TN": {
   "Raw ensemble":     {"R0":0.7018,"R1G":0.6124,"R1D":0.5508},
   "Global conformal": {"R0":0.9215,"R1G":0.8640,"R1D":0.7137},
   "Scaled conformal": {"R0":0.9100,"R1G":0.8404,"R1D":0.7911},
 },
}
METHODS = ["Raw ensemble", "Global conformal", "Scaled conformal"]
NOMINAL = 0.90

COL = {"R0": "#0072B2", "R1G": "#4D4D4D", "R1D": "#D55E00"}
HAT = {"R0": "",        "R1G": "....",    "R1D": ""}
LAB = {"R0": "R0 (ordinary split)",
       "R1G": "R1G (system-disjoint control)",
       "R1D": "R1D (verified chemical separation)"}

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.linewidth": 0.8, "axes.edgecolor": "#333333",
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 3, "ytick.major.size": 3,
    "savefig.dpi": 600, "figure.dpi": 150,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

fig = plt.figure(figsize=(7.2, 3.35))
gs = fig.add_gridspec(1, 2, wspace=0.22, left=0.082, right=0.985,
                      bottom=0.27, top=0.86)
axC = fig.add_subplot(gs[0, 0]); axN = fig.add_subplot(gs[0, 1])

def panel(ax, task, title, show_ylabel):
    x = np.arange(len(METHODS)); w = 0.26
    for j, reg in enumerate(["R0", "R1G", "R1D"]):
        vals = [COV[task][m][reg] for m in METHODS]
        xpos = x + (j - 1) * w
        ax.bar(xpos, vals, w, color=COL[reg], edgecolor="black", linewidth=0.7,
               hatch=HAT[reg], zorder=2)
        for xp, v in zip(xpos, vals):
            ax.annotate(f"{v:.3f}", (xp, v), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=5.9, rotation=90)
    # nominal line
    ax.axhline(NOMINAL, ls="--", lw=1.0, color="black", zorder=3)
    ax.text(-0.5, NOMINAL + 0.015, "nominal 0.90", ha="left", va="bottom",
            fontsize=6.8, style="italic", zorder=5)
    ax.set_xticks(x); ax.set_xticklabels(METHODS, rotation=12, ha="right")
    ax.set_ylim(0, 1.12); ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlim(-0.55, 2.55)
    ax.set_xlabel("Interval construction method")
    if show_ylabel:
        ax.set_ylabel("Empirical coverage (repeat 0)")
    ax.set_title(title, fontsize=9.5, pad=5, loc="left")
    ax.spines[["top", "right"]].set_visible(False)

panel(axC, "TC", r"(a)  $T_{\mathrm{C}}$", True)
panel(axN, "TN", r"(b)  $T_{\mathrm{N}}$", False)

legend_elems = [
    Patch(facecolor=COL["R0"], edgecolor="black", label=LAB["R0"]),
    Patch(facecolor=COL["R1G"], edgecolor="black", hatch="....", label=LAB["R1G"]),
    Patch(facecolor=COL["R1D"], edgecolor="black", label=LAB["R1D"]),
    plt.Line2D([0],[0], ls="--", color="black", lw=1.0, label="nominal 90% coverage"),
]
fig.legend(handles=legend_elems, loc="lower center", ncol=4, frameon=False,
           fontsize=7.2, bbox_to_anchor=(0.5, -0.02),
           handlelength=1.5, columnspacing=1.3)

fig.savefig("results/figures/figure_6_interval_coverage.pdf", bbox_inches="tight")
fig.savefig("results/figures/figure_6_interval_coverage.png", bbox_inches="tight", dpi=600)
print("Saved Figure 6.")
