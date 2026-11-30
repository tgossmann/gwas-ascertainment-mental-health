#!/usr/bin/env python3
"""Main figures from the outputs of 01_build_sets.py and 03_analyse.py.

Fig. 1  Direction QC and concordance of risk alleles between trait groups
Fig. 2  Allele state of risk alleles per trait group (vs matched null and
        other diseases)
Fig. 3  Per trait, ordered by group, with the key group tests
Fig. 4  Allele state by frequency (3 bins, 95% Wilson intervals)

Usage : python3 04_figures.py --sets ../sets --results ../results --out ../figures
Writes PDF (vector, for LaTeX) and PNG (preview) for each figure.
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
ap.add_argument("--results", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

GROUPS = ["wellbeing_spectrum", "internalizing", "sb", "neurodevelopmental", "compulsive"]
LABEL = {"wellbeing_spectrum": "Well-\nbeing", "internalizing": "Internal-\nizing",
         "sb": "SCZ/\nBIP", "neurodevelopmental": "Neuro-\ndevel.",
         "compulsive": "Compul-\nsive", "reference_disease": "Other\ndiseases"}
SHORT = {"wellbeing_spectrum": "Well-being spectrum", "internalizing": "Internalizing",
         "sb": "Schizophrenia/bipolar", "neurodevelopmental": "Neurodevelopmental",
         "compulsive": "Compulsive", "reference_disease": "Other diseases"}
# categorical slots in fixed order (validated palette); grey reserved for reference
COL = {"wellbeing_spectrum": "#257de0", "internalizing": "#00b894", "sb": "#f47230",
       "neurodevelopmental": "#6a4ce2", "compulsive": "#ee7fac", "reference_disease": "#9c9c9c"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8, "axes.titlesize": 9,
    "axes.labelsize": 8, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.6, "lines.linewidth": 2,
    "legend.frameon": False, "pdf.fonttype": 42})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def panel_label(ax, s):
    ax.text(-0.12, 1.04, s, transform=ax.transAxes, fontsize=10, fontweight="bold", color=TEXT)


def rd(name, where):
    f = os.path.join(where, name)
    return pd.read_csv(f, sep="\t") if os.path.exists(f) else None


# ------------------------------------------------------------------ Fig. 1
qc = rd("study_qc.tsv", args.sets)
qx = rd("study_qc_cross_trait.tsv", args.sets)
sl = rd("shared_loci.tsv", args.results)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.2, 1]})
ax = axs[0]
q = pd.concat([qc.assign(check="within trait"),
               (qx.assign(check="vs related traits") if qx is not None else None)])
q = q[q["n_comparisons"] >= 5]
lab_i = 0
for check, marker in (("within trait", "o"), ("vs related traits", "s")):
    d = q[q["check"] == check]
    bad = d["action"] != "keep"
    ax.scatter(d.loc[~bad, "n_comparisons"], d.loc[~bad, "concordance"], s=22, marker=marker,
               facecolor="#84b9f3", edgecolor="white", linewidth=0.6, label=check)
    ax.scatter(d.loc[bad, "n_comparisons"], d.loc[bad, "concordance"], s=34, marker=marker,
               facecolor="#dc3c3d", edgecolor="white", linewidth=0.6, label=f"{check}: inverted")
    for r in d[bad].sort_values("n_comparisons").itertuples():
        ax.annotate(r.study, (r.n_comparisons, r.concordance), xytext=(0.30, 0.10 + 0.075 * lab_i),
                    textcoords="axes fraction", fontsize=6.5, color=TEXT, va="center",
                    arrowprops=dict(arrowstyle="-", lw=0.4, color=TEXT2))
        lab_i += 1
ax.axhline(0.2, color=TEXT2, lw=0.6, ls=":")
ax.set_xscale("log")
ax.set_xlabel("Shared SNPs compared (log scale)")
ax.set_ylabel("Concordance of risk allele")
ax.set_ylim(-0.05, 1.08)
ax.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(-0.02, -0.2), ncol=2)
ax.grid(axis="y", color=GRID, lw=0.5)
ax.set_title("Study-level direction QC", loc="left", color=TEXT)
panel_label(ax, "a")
ax = axs[1]
if sl is not None and len(sl):
    sl = sl.copy()
    sl["pair"] = [f"{SHORT[a]} –\n{SHORT[b]}" for a, b in zip(sl["group_a"], sl["group_b"])]
    y = np.arange(len(sl))
    ax.barh(y, sl["share_same_risk_allele"], height=0.6, color="#257de0", edgecolor="white")
    for yi, (v, n) in enumerate(zip(sl["share_same_risk_allele"], sl["n_shared_snps"])):
        ax.text(min(v, 1) + 0.02, yi, f"{v:.2f} (n={n})", va="center", fontsize=6.5, color=TEXT)
    ax.set_yticks(y, sl["pair"], fontsize=6.5)
    ax.invert_yaxis()
    ax.axvline(0.5, color=TEXT2, lw=0.6, ls=":")
    ax.set_xlim(0, 1.35)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xlabel("Shared SNPs with the same risk allele")
    ax.set_title("Concordance between groups", loc="left", color=TEXT)
panel_label(ax, "b")
fig.tight_layout()
save(fig, "Fig1_direction_qc")

# ------------------------------------------------------------------ Fig. 2
gs = rd("group_summary.tsv", args.results)
ref = rd("reference_traits_summary.tsv", args.results)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for ax, k, title in ((axs[0], "f_minor", "Risk allele is the minor allele"),
                     (axs[1], "f_derived", "Risk allele is the derived allele")):
    sets = [g for g in GROUPS if g in set(gs["set"])]
    x = np.arange(len(sets))
    for xi, g in zip(x, sets):
        r = gs[gs["set"] == g].iloc[0]
        ax.add_patch(plt.Rectangle((xi - 0.3, r[f"null_{k}_lo"]), 0.6,
                                   r[f"null_{k}_hi"] - r[f"null_{k}_lo"],
                                   facecolor="#efefef", edgecolor="none", zorder=0))
        ax.plot([xi - 0.3, xi + 0.3], [r[f"null_{k}"]] * 2, color=TEXT2, lw=1, zorder=1)
        ax.errorbar(xi, r[k], yerr=[[r[k] - r[f"{k}_lo"]], [r[f"{k}_hi"] - r[k]]], fmt="o",
                    ms=6, color=COL[g], mec="white", mew=1, elinewidth=1.5, capsize=0, zorder=3)
        ax.text(xi, min(r[f"{k}_hi"], 0.97) + 0.012, f"n={int(r['n'])}", ha="center",
                fontsize=6.5, color=TEXT2)
    xr = len(sets)
    jitter = np.random.default_rng(1).uniform(-0.18, 0.18, len(ref))
    ax.scatter(xr + jitter, ref[k], s=9, color=COL["reference_disease"], alpha=0.7,
               edgecolor="none", zorder=2)
    ax.plot([xr - 0.25, xr + 0.25], [ref[k].median()] * 2, color=TEXT, lw=1.2)
    sets = sets + ["reference_disease"]
    ax.axhline(0.5, color=TEXT2, lw=0.6, ls=":")
    ax.set_xticks(np.arange(len(sets)), [LABEL[s] for s in sets], fontsize=6.3)
    ax.set_xlim(-0.6, len(sets) - 0.4)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_title(title, loc="left", color=TEXT)
axs[0].set_ylabel("Share of lead SNPs")
panel_label(axs[0], "a"); panel_label(axs[1], "b")
fig.text(0.99, -0.02, "Grey band: 95% of frequency-matched random sets of other disease SNPs; "
         "dotted line: 0.5; right column: individual reference diseases (bar = median).",
         ha="right", fontsize=6, color=TEXT2)
fig.tight_layout()
save(fig, "Fig2_allele_state_groups")

# ------------------------------------------------------------------ Fig. 3
ts = rd("trait_summary.tsv", args.results)
gt = rd("group_tests.tsv", args.results)
ts = ts[ts["n"] >= 5].copy()
ts["o"] = ts["group"].map({g: i for i, g in enumerate(GROUPS)})
ts = ts.sort_values(["o", "n"], ascending=[True, False])
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
for ax, k, title, outcome in ((axs[0], "f_minor", "Minor", "liab_minor"),
                              (axs[1], "f_derived", "Derived", "liab_derived")):
    y = np.arange(len(ts))
    for yi, (_, row) in zip(y, ts.iterrows()):
        ax.plot([row[f"null_{k}_lo"], row[f"null_{k}_hi"]], [yi, yi], color="#d9d9d9", lw=5,
                solid_capstyle="round", zorder=0)
        ax.errorbar(row[k], yi, xerr=[[row[k] - row[f"{k}_lo"]], [row[f"{k}_hi"] - row[k]]],
                    fmt="o", ms=5, color=COL[row["group"]], mec="white", mew=0.8,
                    elinewidth=1.3, capsize=0, zorder=2)
    ax.axvline(0.5, color=TEXT2, lw=0.6, ls=":")
    ax.set_yticks(y, [f"{t} (n={int(n)})" for t, n in zip(ts["set"], ts["n"])], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlabel(f"Share of risk alleles that are {title.lower()}")
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_title(f"{title} allele", loc="left", color=TEXT)
    c = gt[(gt["outcome"] == outcome) & (gt["subset"] == "all lead SNPs")].set_index("test")
    lines = []
    for test, lab in (("well-being spectrum vs internalizing", "Well-being spectrum vs internalizing"),
                      ("heterogeneity among traits within wellbeing_spectrum", "Within well-being spectrum"),
                      ("heterogeneity across groups", "Across groups")):
        if test in c.index and pd.notna(c.loc[test, "p"]):
            lines.append(f"{lab}: p = {c.loc[test, 'p']:.2g}")
    ax.text(0.0, -0.2, "\n".join(lines), transform=ax.transAxes, fontsize=6, color=TEXT2, va="top")
handles = [plt.Line2D([], [], marker="o", ls="", color=COL[g], mec="white", label=SHORT[g])
           for g in GROUPS if g in set(ts["group"])]
handles.append(plt.Line2D([], [], color="#d9d9d9", lw=5, label="95% matched null"))
fig.legend(handles=handles, fontsize=6.5, loc="lower center", ncol=3, bbox_to_anchor=(0.55, -0.16))
panel_label(axs[0], "a"); panel_label(axs[1], "b")
fig.tight_layout()
save(fig, "Fig3_allele_state_traits")

# ------------------------------------------------------------------ Fig. 4
pc = rd("profile_coarse.tsv", args.results)
groups4 = ["wellbeing_spectrum", "internalizing", "sb", "reference_disease"]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for ax, by, title, xl in ((axs[0], "maf", "Risk allele is minor", "Minor allele frequency (EUR)"),
                          (axs[1], "daf", "Risk allele is derived", "Derived allele frequency (EUR)")):
    d = pc[pc["by"] == by]
    bins = list(dict.fromkeys(d["bin"]))
    x = np.arange(len(bins))
    for j, g in enumerate(groups4):
        dd = d[d["set"] == g].set_index("bin").reindex(bins)
        off = (j - 1.5) * 0.18
        ax.errorbar(x + off, dd["share"], yerr=[dd["share"] - dd["lo"], dd["hi"] - dd["share"]],
                    fmt="o", ms=5, color=COL[g], mec="white", mew=0.8, elinewidth=1.4,
                    capsize=0, label=SHORT[g])
        for xi, (v, n) in enumerate(zip(dd["hi"], dd["n"])):
            if pd.notna(v):
                ax.text(xi + off, v + 0.012, f"{int(n)}", ha="center", fontsize=5.2, color=TEXT2)
    lab = [b.replace("(-0.001", "[0").replace(", ", "–") for b in bins]
    lab = [l.replace("0.333", "1/3").replace("0.667", "2/3") for l in lab]
    ax.set_xticks(x, lab, fontsize=6.5)
    ax.axhline(0.5, color=TEXT2, lw=0.6, ls=":")
    ax.set_xlabel(xl)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_title(title, loc="left", color=TEXT)
axs[0].set_ylabel("Share of lead SNPs")
axs[1].legend(fontsize=6.5, loc="upper right")
panel_label(axs[0], "a"); panel_label(axs[1], "b")
fig.text(0.99, -0.02, "95% Wilson intervals; numbers: lead SNPs per bin; dotted line: 0.5.",
         ha="right", fontsize=6, color=TEXT2)
fig.tight_layout()
save(fig, "Fig4_frequency_profiles")
