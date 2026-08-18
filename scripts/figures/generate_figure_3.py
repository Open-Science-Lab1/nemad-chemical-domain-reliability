#!/usr/bin/env python3
"""Figure 3: point reliability (MAE by regime).
Bars are the mean over ten split seeds; error bars are 1 SD; points are the
individual per-seed MAE values."""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

# per-repeat MAE (K)
mae = {
 "TC": {
   "R0":  [67.08,67.25,67.29,67.76,67.93,68.04,68.06,68.26,69.60,70.69],
   "R1G": [79.96,82.60,82.80,83.49,84.17,84.57,84.64,85.49,85.59,89.83],
   "R1D": [127.52,130.27,130.28,131.89,132.81,133.60,138.86,140.31,142.09,152.30],
 },
 "TN": {
   "R0":  [42.13,42.43,42.90,43.37,45.47,47.03,47.32,47.35,48.08,48.54],
   "R1G": [53.25,55.17,55.65,56.15,57.11,57.55,57.63,59.02,60.67,63.38],
   "R1D": [56.83,64.89,76.97,78.15,86.03,91.15,95.66,98.37,100.78,110.10],
 },
}
# means
means = {"TC": {"R0":68.198,"R1G":84.314,"R1D":135.992},
         "TN": {"R0":45.461,"R1G":57.559,"R1D":85.892}}

# colours + hatch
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

fig = plt.figure(figsize=(7.2, 3.15))
gs = fig.add_gridspec(1, 2, wspace=0.22, left=0.085, right=0.985,
                      bottom=0.235, top=0.88)
axC = fig.add_subplot(gs[0, 0]); axN = fig.add_subplot(gs[0, 1])
rng = np.random.default_rng(0)   # jitter for the points

def panel(ax, task, title, ymax, ytick, show_ylabel):
    regimes = ["R0", "R1G", "R1D"]; x = np.arange(3)
    for i, reg in enumerate(regimes):
        vals = mae[task][reg]; m = means[task][reg]; sd = np.std(vals, ddof=1)
        ax.bar(i, m, 0.62, color=COL[reg], edgecolor="black", linewidth=0.7,
               hatch=HAT[reg], zorder=2)
        ax.errorbar(i, m, yerr=sd, fmt="none", ecolor="black", elinewidth=1.0,
                    capsize=3.5, capthick=1.0, zorder=4)
        jit = (rng.random(len(vals)) - 0.5) * 0.26
        ax.scatter(np.full(len(vals), i) + jit, vals, s=11, color="black",
                   alpha=0.75, zorder=5, linewidths=0)
        # mean label
        top = max(m + sd, max(vals))
        ax.annotate(f"{m:.1f}", (i, top), xytext=(0, 5),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=7.2, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(["R0", "R1G", "R1D"])
    ax.set_ylim(0, ymax); ax.set_yticks(ytick)
    ax.set_xlim(-0.6, 2.6)
    ax.set_xlabel("Evaluation regime")
    if show_ylabel:
        ax.set_ylabel(r"Mean absolute error, MAE (K)")
    ax.set_title(title, fontsize=9.5, pad=5, loc="left")
    ax.spines[["top", "right"]].set_visible(False)

panel(axC, "TC", r"(a)  $T_{\mathrm{C}}$", 170, np.arange(0,171,30), True)
panel(axN, "TN", r"(b)  $T_{\mathrm{N}}$", 130, np.arange(0,131,20), False)

# legend
legend_elems = [
    Patch(facecolor=COL["R0"], edgecolor="black", label=LAB["R0"]),
    Patch(facecolor=COL["R1G"], edgecolor="black", hatch="....", label=LAB["R1G"]),
    Patch(facecolor=COL["R1D"], edgecolor="black", label=LAB["R1D"]),
    plt.Line2D([0],[0], marker="o", color="black", ls="none", ms=4,
               label="individual split seed"),
    plt.Line2D([0],[0], color="black", lw=1.0, label=r"mean $\pm$ 1 SD"),
]
fig.legend(handles=legend_elems, loc="lower center", ncol=3, frameon=False,
           fontsize=7.4, bbox_to_anchor=(0.5, -0.02),
           handlelength=1.6, columnspacing=1.6)

fig.savefig("results/figures/figure_3_point_reliability.pdf", bbox_inches="tight")
fig.savefig("results/figures/figure_3_point_reliability.png", bbox_inches="tight", dpi=600)
print("Saved Figure 3.")
