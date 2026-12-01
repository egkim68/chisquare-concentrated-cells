"""Figures 1 and 2 as PNG files.

Usage: python3 make_figures.py OUTDIR FIGDIR [DPI]

Run analysis.py first. DPI defaults to 600.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

D, F = sys.argv[1], sys.argv[2]
DPI = int(sys.argv[3]) if len(sys.argv) > 3 else 600
os.makedirs(F, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#555555",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
})
BLUE, LIGHT, RED, BLACK = "#1f4e9c", "#5a8fd6", "#c0392b", "#000000"


# ------------------------------------------------ Figure 1
# power of the chi-square test and the cell test by table size (Experiment 1)

e1 = pd.read_csv(os.path.join(D, "analysis", "exp1_rates.csv"), keep_default_na=False)
g = (e1[e1.pattern != "null"]
     .groupby(["pattern", "df"])[["chisq_rate", "fisher_bonf_rate"]]
     .mean()
     .reset_index())

fig, ax = plt.subplots(figsize=(5.2, 3.3))
lines = [("one_cell", "Cell test, one standout cell", BLUE, "o"),
         ("two_cells", "Cell test, two standout cells", LIGHT, "s"),
         ("diffuse", "Cell test, spread-out association", RED, "^")]
for pat, lab, col, mk in lines:
    x = g[g.pattern == pat]
    ax.plot(x.df, x.fisher_bonf_rate, marker=mk, ms=5, color=col, label=lab, lw=1.4)
x = g.groupby("df").chisq_rate.mean()
ax.plot(x.index, x.values, color=BLACK, lw=1.4, ls="--", marker="x", ms=5,
        label="Chi-square test, all patterns")

ax.set_xscale("log")
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xticks([2, 6, 12, 35, 63])
ax.set_xticklabels(["2×3", "3×4", "4×5", "6×8", "8×10"])
ax.set_xlabel("Table size")
ax.set_ylabel("Power")
ax.set_ylim(0, 1)
ax.grid(axis="y", color="#e5e5e5", lw=0.6)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=7.5, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(F, "Figure_1.png"), dpi=DPI)
plt.close(fig)


# ------------------------------------------------ Figure 2
# neighbor flags and F1 score by average cases per cell (Experiment 2)

d = pd.read_csv(os.path.join(D, "exp2_map.csv"))
d = d[(d.K > 0) & (d.layout == "scattered")
      & d.method.isin(["ASR_bonf", "Robust_mc"])].copy()
d["size"] = d.I.astype(str) + "×" + d.J.astype(str)
d["cpc"] = d.N / (d.I * d.J)  # cases per cell
s = (d.groupby(["method", "size", "N"])
     .agg(cpc=("cpc", "first"), nb=("fp_linked", "mean"), f1=("f1", "mean"))
     .reset_index())
s.to_csv(os.path.join(F, "figure2_data.csv"), index=False)

marks = {"4×5": "o", "6×8": "s", "8×10": "^"}
meth = [("ASR_bonf", "Adjusted residuals (Bonferroni)", RED),
        ("Robust_mc", "Robust refit", BLUE)]
panels = [("nb", "Neighbor flags per table", "(a) Neighbor flags"),
          ("f1", "F1 score", "(b) F1 score")]

fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9))
for a, (col_y, ylab, title) in zip(axes, panels):
    for m, lab, c in meth:
        t = s[s.method == m].sort_values("cpc")
        a.plot(t.cpc, t[col_y], color=c, lw=1.0, alpha=0.6)
        for sz, mk in marks.items():
            u = t[t["size"] == sz]
            a.scatter(u.cpc, u[col_y], marker=mk, s=30, color=c,
                      edgecolor="white", linewidth=0.8, zorder=3)
    a.set_xscale("log")
    a.xaxis.set_minor_locator(NullLocator())
    a.set_xticks([2.5, 10, 25, 50, 100, 250])
    a.set_xticklabels(["2.5", "10", "25", "50", "100", "250"])
    a.set_xlabel("Average cases per cell (N / number of cells)")
    a.set_ylabel(ylab)
    a.set_title(title, loc="left", fontsize=9)
    a.grid(axis="y", color="#e5e5e5", lw=0.6)
    a.set_axisbelow(True)
axes[1].set_ylim(0, 1)

h = [Line2D([0], [0], color=c, lw=1.4, label=lab) for _, lab, c in meth]
h += [Line2D([0], [0], marker=mk, color="#555555", lw=0, ms=5, label=sz)
      for sz, mk in marks.items()]
axes[0].legend(handles=h, frameon=False, fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(F, "Figure_2.png"), dpi=DPI)
plt.close(fig)

print("figures saved to", F)
