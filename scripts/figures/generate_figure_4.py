#!/usr/bin/env python3
"""Figure 4: mean absolute error versus nearest-training D1 distance.
Records are grouped into five equal-frequency (quintile) bins per task and
regime; each point is the bin-median D1 and the bin mean absolute error."""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# quintile values (d1_median, mae_K)
D = {
 "TC": {
   "R0":  ([0.052,0.175,0.488,1.107,3.010],[43.6,55.8,67.4,80.2,106.6]),
   "R1G": ([0.567,1.023,1.557,2.476,3.915],[56.4,65.6,108.6,107.8,110.7]),
   "R1D": ([1.878,3.306,4.155,4.711,6.034],[112.0,116.4,151.3,151.4,106.5]),
 },
 "TN": {
   "R0":  ([0.089,0.535,1.080,1.944,3.657],[31.3,39.5,44.1,47.8,48.0]),
   "R1G": ([0.659,1.192,1.831,2.780,4.577],[32.6,59.6,52.8,61.9,69.0]),
   "R1D": ([2.203,3.259,3.951,4.729,5.954],[80.5,114.0,111.5,90.6,81.7]),
 },
}

# colours, markers, line styles
STYLE = {
 "R0":  dict(color="#0072B2", marker="o", ls="-",  label="R0 (ordinary split)"),
 "R1G": dict(color="#4D4D4D", marker="s", ls="--", label="R1G (system-disjoint control)"),
 "R1D": dict(color="#D55E00", marker="^", ls="-.", label="R1D (verified chemical separation)"),
}

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.linewidth": 0.8, "axes.edgecolor": "#333333",
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 3, "ytick.major.size": 3,
    "savefig.dpi": 600, "figure.dpi": 150,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

fig = plt.figure(figsize=(7.2, 3.15))
gs = fig.add_gridspec(1, 2, wspace=0.20, left=0.085, right=0.985,
                      bottom=0.235, top=0.88)
axC = fig.add_subplot(gs[0, 0]); axN = fig.add_subplot(gs[0, 1])

def panel(ax, task, title, xmax, ymax, ytick, show_ylabel):
    for reg in ["R0", "R1G", "R1D"]:
        x, y = D[task][reg]
        st = STYLE[reg]
        ax.plot(x, y, color=st["color"], ls=st["ls"], lw=1.3, marker=st["marker"],
                ms=5.2, mec="black", mew=0.5, zorder=3, label=st["label"])
    ax.set_xlim(0, xmax); ax.set_ylim(0, ymax); ax.set_yticks(ytick)
    ax.set_xlabel(r"Nearest-development $D_1$ distance (bin median)")
    if show_ylabel:
        ax.set_ylabel(r"Mean absolute error, MAE (K)")
    ax.set_title(title, fontsize=9.5, pad=5, loc="left")
    ax.spines[["top", "right"]].set_visible(False)

panel(axC, "TC", r"(a)  $T_{\mathrm{C}}$", 6.6, 170, np.arange(0,171,30), True)
panel(axN, "TN", r"(b)  $T_{\mathrm{N}}$", 6.6, 130, np.arange(0,131,20), False)

# legend
handles, labels = axC.get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
           fontsize=7.6, bbox_to_anchor=(0.5, -0.01),
           handlelength=2.4, columnspacing=1.8)

fig.savefig("results/figures/figure_4_error_vs_distance.pdf", bbox_inches="tight")
fig.savefig("results/figures/figure_4_error_vs_distance.png", bbox_inches="tight", dpi=600)
print("Saved Figure 4.")
