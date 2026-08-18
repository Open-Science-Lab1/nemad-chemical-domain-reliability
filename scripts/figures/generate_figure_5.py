#!/usr/bin/env python3
"""Figure 5: ranking reliability (Spearman rho and top-decile nDCG).
Bars are the mean over ten split seeds; error bars are 1 SD across seeds."""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from decimal import Decimal, ROUND_HALF_UP

def r3(v):
    return str(Decimal(str(v)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))

# ten-seed mean and SD
RHO = {"TC": {"R0":(0.910759,0.003159),"R1G":(0.876302,0.008210),"R1D":(0.758709,0.070769)},
       "TN": {"R0":(0.828443,0.012051),"R1G":(0.798299,0.014113),"R1D":(0.595921,0.067594)}}
NDCG= {"TC": {"R0":(0.958155,0.005427),"R1G":(0.940292,0.005523),"R1D":(0.888487,0.047026)},
       "TN": {"R0":(0.961906,0.008724),"R1G":(0.933522,0.011571),"R1D":(0.847881,0.048502)}}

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

fig = plt.figure(figsize=(7.2, 3.2))
gs = fig.add_gridspec(1, 2, wspace=0.24, left=0.085, right=0.985,
                      bottom=0.245, top=0.88)
axL = fig.add_subplot(gs[0, 0]); axR = fig.add_subplot(gs[0, 1])

def panel(ax, data, ylabel, title):
    tasks = ["TC", "TN"]; regimes = ["R0", "R1G", "R1D"]
    xt = np.arange(len(tasks)); w = 0.26
    for j, reg in enumerate(regimes):
        means = [data[t][reg][0] for t in tasks]
        sds   = [data[t][reg][1] for t in tasks]
        xpos = xt + (j - 1) * w
        ax.bar(xpos, means, w, color=COL[reg], edgecolor="black", linewidth=0.7,
               hatch=HAT[reg], zorder=2)
        ax.errorbar(xpos, means, yerr=sds, fmt="none", ecolor="black",
                    elinewidth=1.0, capsize=3, capthick=1.0, zorder=4)
        for xp, m, sd in zip(xpos, means, sds):
            ax.annotate(r3(m), (xp, m + sd), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=6.4)
    ax.set_xticks(xt); ax.set_xticklabels([r"$T_{\mathrm{C}}$", r"$T_{\mathrm{N}}$"])
    ax.set_ylim(0, 1.05); ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9.5, pad=5, loc="left")
    ax.spines[["top", "right"]].set_visible(False)

panel(axL, RHO,  r"Spearman's $\rho$",  r"(a)  Rank correlation")
panel(axR, NDCG, "Top-decile nDCG",     r"(b)  Top-decile ranking quality")

legend_elems = [
    Patch(facecolor=COL["R0"], edgecolor="black", label=LAB["R0"]),
    Patch(facecolor=COL["R1G"], edgecolor="black", hatch="....", label=LAB["R1G"]),
    Patch(facecolor=COL["R1D"], edgecolor="black", label=LAB["R1D"]),
    plt.Line2D([0],[0], color="black", lw=1.0, label=r"mean $\pm$ 1 SD"),
]
fig.legend(handles=legend_elems, loc="lower center", ncol=4, frameon=False,
           fontsize=7.3, bbox_to_anchor=(0.5, -0.02),
           handlelength=1.5, columnspacing=1.4)

fig.savefig("results/figures/figure_5_ranking_reliability.pdf", bbox_inches="tight")
fig.savefig("results/figures/figure_5_ranking_reliability.png", bbox_inches="tight", dpi=600)
print("Saved Figure 5.")
