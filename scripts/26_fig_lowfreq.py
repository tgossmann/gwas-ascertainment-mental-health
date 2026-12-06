#!/usr/bin/env python3
"""Figure 4 (v26): excess of minor risk alleles at low-frequency lead SNPs (MAF < 5%).

a  Excess over the discovery expectation (corrected effects) per trait, European
   frequencies: other diseases and psychiatric disorders; marker area ~ number of
   low-frequency lead SNPs; horizontal bar: mean over traits (traits with >= 5).
b  Psychiatric minus other diseases under the analysis variants of
   24_rare_check.py, European (circles) and African (squares) frequencies,
   95% block-bootstrap intervals.

Usage : python3 26_fig_lowfreq.py --res ../results_tex --fig ../figures
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--res", default="../results_tex")
ap.add_argument("--fig", default="../figures")
a = ap.parse_args()
plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "legend.frameon": False, "pdf.fonttype": 42})
TEXT2 = "#555555"
NAMES = {"ADHD": "ADHD", "AN": "Anorexia nervosa", "ANX": "Anxiety", "ASD": "Autism", "BIP": "Bipolar",
         "MDD": "Major depression", "OCD": "OCD", "PTSD": "PTSD", "SCZ": "Schizophrenia",
         "AF": "Atrial fibrillation", "AST": "Asthma", "BRCA": "Breast cancer", "CAD": "Coronary artery d.",
         "IBD": "Inflammatory bowel d.", "PRCA": "Prostate cancer", "RA": "Rheumatoid arthritis",
         "T2D": "Type 2 diabetes"}
tr = pd.read_csv(os.path.join(a.res, "v26_lowfreq_traits.tsv"), sep="\t")
lf = pd.read_csv(os.path.join(a.res, "v26_lowfreq_check.tsv"), sep="\t")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.47, 6.6), gridspec_kw={"height_ratios": [17, 7.5], "hspace": 0.42})

# ---- a: per trait (horizontal dot plot)
e = tr[tr["pop"] == "eur"]
ylab, ypos, y0 = [], [], 0
for side, col, mk, glab in (("psychiatric", "#e0457b", "s", "Psychiatric disorders"),
                            ("other", "#6e6e6e", "o", "Other diseases")):
    y = e[e["side"] == side].sort_values("excess_c", ascending=False)
    pos = np.arange(y0, y0 + len(y))
    ax1.scatter(100 * y["excess_c"], pos, s=10 + 2.2 * np.sqrt(y["n"].to_numpy()) * 4, color=col,
                marker=mk, edgecolor="white", linewidth=0.6, zorder=3,
                label=f"{glab} (dashed: mean {100 * y.loc[y['n'] >= 5, 'excess_c'].mean():+.1f})".replace("-", "−"))
    m = 100 * y.loc[y["n"] >= 5, "excess_c"].mean()
    ax1.plot([m, m], [pos[0] - 0.45, pos[-1] + 0.45], color=col, lw=1.2, ls="--", zorder=2)
    ylab += [f"{NAMES[t]} ({n})" for t, n in zip(y["trait"], y["n"])]
    ypos += list(pos)
    y0 += len(y) + 1
ax1.axvline(0, color=TEXT2, lw=0.7, ls=":")
ax1.set_yticks(ypos, ylab)
ax1.set_ylim(y0 - 1.5, -0.8)
ax1.set_xlabel("Excess of minor risk alleles over the discovery expectation (percentage points)")
from matplotlib.lines import Line2D
ax1.legend(handles=[Line2D([], [], ls="none", marker=h.get_paths and ("s" if i == 0 else "o"), ms=6,
                           color=c, mec="white") for i, (h, c) in enumerate(zip(ax1.collections[:2], ("#e0457b", "#6e6e6e")))],
           labels=[c.get_label() for c in ax1.collections[:2]], loc="lower right", fontsize=8,
           handletextpad=0.3, borderaxespad=0.2)
ax1.text(0.99, 0.15, "marker size: number of low-frequency\nlead SNPs (in brackets)", transform=ax1.transAxes,
         ha="right", va="bottom", fontsize=8, color=TEXT2)
ax1.margins(x=0.05)
ax1.text(-0.42, 1.0, "a", transform=ax1.transAxes, fontsize=10, fontweight="bold")

# ---- b: variants
variants = [("all", "trait", "observed", "All psychiatric GWAS, observed effects"),
            ("all", "trait", "corrected", "All psychiatric GWAS, corrected effects"),
            ("all", "snp", "corrected", "All, lead SNPs pooled, corrected effects"),
            ("large", "trait", "corrected", "Six large GWAS, corrected effects"),
            ("large", "snp", "corrected", "Six large, lead SNPs pooled, corrected")]

for pop, col, mk, off, lab in (("eur", "#191919", "o", -0.13, "European frequencies"),
                               ("afr", "#e0457b", "s", 0.13, "African frequencies")):
    for i, (sub, wt, ex, _) in enumerate(variants):
        x = lf[(lf["pop"] == pop) & (lf["subset"] == sub) & (lf["weighting"] == wt) & (lf["expectation"] == ex)].iloc[0]
        ax2.plot([100 * x["lo"], 100 * x["hi"]], [i + off] * 2, color=col, lw=1.6, solid_capstyle="butt")
        ax2.plot(100 * x["d"], i + off, mk, color=col, mec="white", ms=6, label=lab if i == 0 else None)
ax2.axvline(0, color=TEXT2, lw=0.7, ls=":")
ax2.set_yticks(range(len(variants)), [v[3] for v in variants])
ax2.set_ylim(len(variants) - 0.5, -0.9)
ax2.set_xlabel("Psychiatric minus other diseases, traits weighted equally unless pooled\n(percentage points, 95% block-bootstrap interval)")
ax2.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=8, handletextpad=0.3, borderaxespad=0.1)
ax2.text(-0.42, 1.08, "b", transform=ax2.transAxes, fontsize=10, fontweight="bold")
ax2.margins(x=0.06)

os.makedirs(a.fig, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(a.fig, f"Fig_v26_lowfreq.{ext}"), dpi=300, bbox_inches="tight")
print("saved")
