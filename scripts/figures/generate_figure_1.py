#!/usr/bin/env python3
"""Figure 1: study design schematic."""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "savefig.dpi": 600, "figure.dpi": 150,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

INK="#222222"
PIPE="#EAF2F8";  PIPE_E="#0072B2"
OUT1="#FBEEE6";  OUT1_E="#D55E00"
OUT2="#EDEDED";  OUT2_E="#4D4D4D"
ARROW="#555555"

fig, ax = plt.subplots(figsize=(7.2, 3.7))
ax.set_xlim(0, 100); ax.set_ylim(0, 64)
ax.axis("off")

def box(x, y, w, h, title, body, fc, ec, tcol=INK, title_size=8.0, body_size=7.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle="round,pad=0.6,rounding_size=2.2",
                 linewidth=1.2, edgecolor=ec, facecolor=fc, zorder=2))
    cx, cy = x + w/2, y + h/2
    ax.text(cx, cy + h*0.19, title, ha="center", va="center",
            fontsize=title_size, fontweight="bold", color=tcol, zorder=3)
    ax.text(cx, cy - h*0.22, body, ha="center", va="center",
            fontsize=body_size, color=tcol, zorder=3, linespacing=1.3)
    return (cx, cy, x, y, w, h)

def arrow(p1, p2, rad=0.0, lw=1.4, color=ARROW):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=12,
                 lw=lw, color=color, connectionstyle=f"arc3,rad={rad}",
                 zorder=1, shrinkA=2, shrinkB=2))

# top row
W, H, gap = 20.5, 13.5, 5.5
x0 = 0.75; ytop = 46
titles = ["Data", "Features", "Evaluation regimes", "Leakage control"]
bodies = ["Frozen NEMAD\n$T_{\\mathrm{C}}$ and $T_{\\mathrm{N}}$ cohorts",
          "Composition\ndescriptors P1, P2",
          "R0 / R1G / R1D\n+ R2 stress tests",
          "Fit / calibration / test\nmembership audited"]
centres = []
for i in range(4):
    x = x0 + i*(W+gap)
    ts = 7.4 if titles[i] in ("Evaluation regimes", "Leakage control") else 8.0
    centres.append(box(x, ytop, W, H, titles[i], bodies[i], PIPE, PIPE_E, title_size=ts))

for i in range(3):
    (_,cy1,x1,_,w1,_) = centres[i]
    (_,cy2,x2,_,_,_) = centres[i+1]
    arrow((x1+w1, cy1), (x2, cy2))

# bottom row
BW, BH = 36, 13.5
yb = 15
xb1 = 6
xb2 = 58
o1 = box(xb1, yb, BW, BH, "Point & ranking readout",
         "MAE, $\\rho$, nDCG,\nhigh-$T$ retrieval", OUT1, OUT1_E, title_size=8.0)
o2 = box(xb2, yb, BW, BH, "Interval & domain readout",
         "coverage, width,\n$D_1$, $D_2$, AUC", OUT2, OUT2_E, title_size=8.0)

# arrows to outcomes
(_,_,x3,_,w3,_) = centres[2]   # evaluation regimes
(_,_,x4,_,w4,_) = centres[3]   # leakage control
arrow((x3+w3*0.35, ytop), (xb1+BW*0.55, yb+BH), rad=-0.20)
arrow((x4+w4*0.60, ytop), (xb2+BW*0.5, yb+BH), rad=0.16)

# title
ax.text(50, 61.5, "Leakage-controlled full-study design", ha="center",
        va="center", fontsize=11, fontweight="bold", color=INK)

# note near the regimes box
ax.text(2.0, 33.5,
        "verified chemical separation\nrequired before “R1D”",
        ha="left", va="center", fontsize=6.4, style="italic", color=OUT1_E)

fig.savefig("results/figures/figure_1_study_design.pdf", bbox_inches="tight")
fig.savefig("results/figures/figure_1_study_design.png", bbox_inches="tight", dpi=600)
print("Saved Figure 1.")
