#!/usr/bin/env python3
"""Figure 2: domain-separation verification (Cliff's delta and domain AUC)."""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

delta = {
    "TC": {"R1G": {"D1": 0.5117053013736927, "D2": 0.5608159946282885},
           "R1D": {"D1": 0.8388027415599324, "D2": 0.8804221478566663}},
    "TN": {"R1G": {"D1": 0.3356975903987838, "D2": 0.4404601126426995},
           "R1D": {"D1": 0.7757123213331212, "D2": 0.6382044157190130}},
}
auc = {"TC": {"R1G": 0.5487758389150368, "R1D": 0.9585039705768622},
       "TN": {"R1G": 0.5331338402330050, "R1D": 0.9763566033809505}}
SMALL, MEDIUM = 0.147, 0.33
AUC_PASS, CHANCE = 0.70, 0.50

BLUE = "#0072B2"; VERM = "#D55E00"; GREY = "#4D4D4D"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.linewidth": 0.8, "axes.edgecolor": "#333333",
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 3, "ytick.major.size": 3,
    "savefig.dpi": 600, "figure.dpi": 150,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

fig = plt.figure(figsize=(7.2, 3.05))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.95], wspace=0.34,
                      left=0.075, right=0.99, bottom=0.235, top=0.88)
axC = fig.add_subplot(gs[0, 0]); axN = fig.add_subplot(gs[0, 1]); axA = fig.add_subplot(gs[0, 2])

def delta_panel(ax, task, title, show_ylabel):
    metrics = ["D1", "D2"]; x = np.arange(len(metrics)); w = 0.38
    r1g = [delta[task]["R1G"][m] for m in metrics]
    r1d = [delta[task]["R1D"][m] for m in metrics]
    b1 = ax.bar(x - w/2, r1g, w, color=BLUE, edgecolor="black", linewidth=0.7,
                hatch="////", zorder=3)
    b2 = ax.bar(x + w/2, r1d, w, color=VERM, edgecolor="black", linewidth=0.7, zorder=3)
    ax.axhline(MEDIUM, ls="--", lw=0.9, color=GREY, zorder=1)
    ax.axhline(SMALL, ls=":", lw=1.0, color=GREY, zorder=1)
    # threshold labels
    ax.text(1.58, MEDIUM+0.014, "medium (0.33)", ha="right", va="bottom",
            fontsize=6.6, color=GREY, style="italic", zorder=4)
    ax.text(1.58, SMALL+0.014, "small (0.147)", ha="right", va="bottom",
            fontsize=6.6, color=GREY, style="italic", zorder=4)
    for bars in (b1, b2):
        for r in bars:
            ax.annotate(f"{r.get_height():.2f}", (r.get_x()+r.get_width()/2, r.get_height()),
                        xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(x); ax.set_xticklabels([r"$D_1$", r"$D_2$"])
    ax.set_ylim(0, 1.0); ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlim(-0.62, 1.62)
    ax.set_xlabel("Distance metric")
    if show_ylabel:
        ax.set_ylabel(r"Cliff's $\delta$ (shifted regime vs. R0)")
    ax.set_title(title, fontsize=9.5, pad=5, loc="left")
    ax.spines[["top", "right"]].set_visible(False)

delta_panel(axC, "TC", r"(a)  $T_{\mathrm{C}}$", True)
delta_panel(axN, "TN", r"(b)  $T_{\mathrm{N}}$", False)

labels = [r"$T_{\mathrm{C}}$"+"\nR1G", r"$T_{\mathrm{C}}$"+"\nR1D",
          r"$T_{\mathrm{N}}$"+"\nR1G", r"$T_{\mathrm{N}}$"+"\nR1D"]
vals = [auc["TC"]["R1G"], auc["TC"]["R1D"], auc["TN"]["R1G"], auc["TN"]["R1D"]]
cols = [BLUE, VERM, BLUE, VERM]; hatch = ["////", "", "////", ""]
xa = np.arange(4)
bars = axA.bar(xa, vals, 0.64, color=cols, edgecolor="black", linewidth=0.7, zorder=3)
for bar, h in zip(bars, hatch):
    bar.set_hatch(h)
axA.axhline(AUC_PASS, ls="--", lw=0.9, color=GREY, zorder=1)
axA.axhline(CHANCE, ls="-", lw=0.8, color="#999999", zorder=1)
axA.text(3.55, AUC_PASS+0.014, "pass $\\geq$ 0.70", ha="right", va="bottom",
         fontsize=6.6, color=GREY, style="italic", zorder=4)
axA.text(3.55, CHANCE+0.014, "chance (0.50)", ha="right", va="bottom",
         fontsize=6.6, color="#999999", style="italic", zorder=4)
for bar in bars:
    axA.annotate(f"{bar.get_height():.3f}", (bar.get_x()+bar.get_width()/2, bar.get_height()),
                 xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=6.8)
axA.set_xticks(xa); axA.set_xticklabels(labels, fontsize=7.4)
axA.set_ylim(0, 1.0); axA.set_yticks(np.arange(0, 1.01, 0.2))
axA.set_xlim(-0.6, 3.6)
axA.set_ylabel("Domain-classifier AUC")
axA.set_title("(c)  Verification criterion", fontsize=9.5, pad=5, loc="left")
axA.spines[["top", "right"]].set_visible(False)

legend_elems = [
    Patch(facecolor=VERM, edgecolor="black", label="R1D \u2014 chemical shift verified"),
    Patch(facecolor=BLUE, edgecolor="black", hatch="////", label="R1G \u2014 shift not verified"),
    plt.Line2D([0], [0], ls="--", color=GREY, lw=0.9, label="medium-effect / AUC-pass threshold"),
    plt.Line2D([0], [0], ls=":", color=GREY, lw=1.0, label="small-effect threshold"),
]
fig.legend(handles=legend_elems, loc="lower center", ncol=2, frameon=False,
           fontsize=7.6, bbox_to_anchor=(0.5, -0.02), handlelength=1.7, columnspacing=2.2)

fig.savefig("results/figures/figure_2_domain_separation.pdf", bbox_inches="tight")
fig.savefig("results/figures/figure_2_domain_separation.png", bbox_inches="tight", dpi=600)
print("Saved Figure 2.")
