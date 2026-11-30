#!/usr/bin/env python3
"""UpSet plot of loci shared between trait groups.

A locus is defined on the pooled group-level lead SNPs: greedy clumping by
p value (one index SNP per 500 kb, as for the lead SNPs themselves); every
group lead SNP is assigned to the strongest index SNP within 500 kb. A locus
belongs to every group that has a lead SNP assigned to it.

Usage : python3 11_upset.py --sets ../g_sets_flip --out ../figures
Output: Fig1_shared_loci.pdf/.png, ../results_tex/shared_loci_upset.tsv
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--sets", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--window", type=int, default=500_000)
ap.add_argument("--name", default="Fig1_shared_loci")
ap.add_argument("--min-loci", type=int, default=1, help="plot only combinations with at least this many loci")
ap.add_argument("--table", default="shared_loci_upset.tsv")
args = ap.parse_args()

GROUPS = ["wellbeing_spectrum", "internalizing", "sb", "neurodevelopmental", "compulsive"]
NAME = {"wellbeing_spectrum": "Well-being spectrum", "internalizing": "Internalizing",
        "sb": "Schizophrenia–bipolar", "neurodevelopmental": "Neurodevelopmental",
        "compulsive": "Compulsive"}
COL = {"wellbeing_spectrum": "#257de0", "internalizing": "#00b894", "sb": "#f47230",
       "neurodevelopmental": "#6a4ce2", "compulsive": "#ee7fac"}
TEXT, TEXT2, GRID, OFF = "#191919", "#666666", "#e6e6e6", "#d9d9d9"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.edgecolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "pdf.fonttype": 42})

d = pd.read_csv(os.path.join(args.sets, "group_snps.tsv"), sep="\t", dtype={"chr": str})
d["chr"] = d["chr"].str.replace(r"\.0$", "", regex=True)
d = d.sort_values("p").reset_index(drop=True)

# index SNPs by greedy clumping of the pooled lead SNPs
locus = np.full(len(d), -1)
centres = {}                                    # chr -> list of (pos, locus id)
nxt = 0
for i, r in d.iterrows():
    for pos, lid in centres.get(r.chr, []):     # strongest centre first
        if abs(r.pos - pos) <= args.window:
            locus[i] = lid
            break
    else:
        centres.setdefault(r.chr, []).append((r.pos, nxt))
        locus[i] = nxt
        nxt += 1
d["locus"] = locus
mem = d.groupby("locus")["group"].agg(lambda s: frozenset(s))
combos = mem.value_counts()
combos = combos[[len(c) > 0 for c in combos.index]]
rows = pd.DataFrame({"groups": [" & ".join(NAME[g] for g in GROUPS if g in c) for c in combos.index],
                     "n_groups": [len(c) for c in combos.index], "n_loci": combos.values})
os.makedirs(os.path.join(os.path.dirname(args.out.rstrip("/")), "results_tex"), exist_ok=True)
rows.to_csv(os.path.join(os.path.dirname(args.out.rstrip("/")), "results_tex", args.table),
            sep="\t", index=False)
print(f"{len(mem)} loci in total")
print(rows.to_string(index=False))

# ------------------------------------------------------------------ plot
order = [c for c in sorted(combos.index, key=lambda c: (-combos[c])) if combos[c] >= args.min_loci]
present = [g for g in GROUPS if any(g in c for c in order)]
set_size = {g: sum(combos[c] for c in combos.index if g in c) for g in present}
n = len(order)
fig = plt.figure(figsize=(max(5.0, 0.3 * n + 3.6), 3.4))
gs = fig.add_gridspec(2, 3, width_ratios=[0.8, 1.35, max(n * 0.3, 2.5)], height_ratios=[1.5, 1],
                      wspace=0.02, hspace=0.05)
axb = fig.add_subplot(gs[0, 2])
axm = fig.add_subplot(gs[1, 2], sharex=axb)
axn = fig.add_subplot(gs[1, 1], sharey=axm)
axs = fig.add_subplot(gs[1, 0], sharey=axm)
x = np.arange(n)
heights = [combos[c] for c in order]
cols = [COL[next(iter(c))] if len(c) == 1 else "#4d4d4d" for c in order]
axb.bar(x, heights, width=0.62, color=cols, edgecolor="white")
for xi, h in zip(x, heights):
    axb.text(xi, h + max(heights) * 0.015, str(h), ha="center", va="bottom", fontsize=6.5, color=TEXT)
axb.set_ylabel("Loci", color=TEXT)
axb.tick_params(axis="x", bottom=False, labelbottom=False)
axb.grid(axis="y", color=GRID, lw=0.5)
axb.set_axisbelow(True)
axb.text(0.99, 0.97, "dark bars: loci shared between groups", transform=axb.transAxes,
         ha="right", va="top", fontsize=6.5, color=TEXT2)
ys = {g: i for i, g in enumerate(present)}
for g in present:
    for ax in (axm, axn):
        if ys[g] % 2 == 0:
            ax.axhspan(ys[g] - 0.5, ys[g] + 0.5, color="#f5f5f5", zorder=0, lw=0)
for xi, c in zip(x, order):
    for g in present:
        axm.scatter(xi, ys[g], s=30, color=COL[g] if g in c else OFF, zorder=3,
                    edgecolor="white", linewidth=0.5)
    yy = [ys[g] for g in present if g in c]
    if len(yy) > 1:
        axm.plot([xi, xi], [min(yy), max(yy)], color="#4d4d4d", lw=1.6, zorder=2)
axm.set_ylim(len(present) - 0.5, -0.5)
axm.set_xlim(-0.6, n - 0.4)
axm.axis("off")
axn.set_xlim(0, 1)
for g in present:
    axn.text(0.5, ys[g], NAME[g], ha="center", va="center", fontsize=7, color=TEXT)
axn.axis("off")
axs.barh([ys[g] for g in present], [set_size[g] for g in present], height=0.6,
         color=[COL[g] for g in present], edgecolor="white")
for g in present:
    axs.text(set_size[g] + 8, ys[g], str(set_size[g]), ha="right", va="center", fontsize=6.5, color=TEXT)
axs.set_xlim(max(set_size.values()) * 1.35, 0)
axs.set_xlabel("Loci per group", color=TEXT)
axs.spines["left"].set_visible(False)
axs.tick_params(axis="y", left=False, labelleft=False)
fig.savefig(os.path.join(args.out, f"{args.name}.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(args.out, f"{args.name}.png"), dpi=200, bbox_inches="tight")
print("wrote Fig1_shared_loci")
