#!/usr/bin/env python3
"""Figures for the revised storyline.

Fig. 1   Odds ratio of the 2x2 joint allele state per trait group and
         population (from 09_fisher_2x2.py): OR > 1 = risk alleles tend to be
         the minor allele (footprint of selection against risk).
Fig. S1  Direction quality control, simplified: every study as one dot per
         trait (concordance with other studies of the trait or with related
         traits), inverted studies in red with their accession; and
         concordance of risk alleles between groups after correction.

Usage : python3 10_figures_or.py --base .. --out ../figures
        (reads g_results_flip[_<pop>]/fisher_2x2.tsv for every population
         present, g_sets_flip/study_qc*.tsv and g_results_flip/shared_loci.tsv)
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="..")
ap.add_argument("--out", default="../figures")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
B = args.base

# same validated categorical palette as 04_figures.py; grey reserved for reference
COL = {"wellbeing_spectrum": "#257de0", "internalizing": "#00b894", "sb": "#f47230",
       "neurodevelopmental": "#6a4ce2", "other diseases": "#6e6e6e"}
SHORT = {"wellbeing_spectrum": "Well-being spectrum", "internalizing": "Internalizing",
         "sb": "Schizophrenia–bipolar", "neurodevelopmental": "Neurodevelopmental",
         "other diseases": "Other diseases"}
POPS = [("eur", "", "European"), ("afr", "_afr", "African"), ("eas", "_eas", "East Asian"),
        ("sas", "_sas", "South Asian"), ("amr", "_amr", "American")]
MARK = {"eur": "o", "afr": "s", "eas": "D", "sas": "^", "amr": "v"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8, "axes.titlesize": 9,
    "axes.labelsize": 8, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.6, "legend.frameon": False,
    "pdf.fonttype": 42})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def odds(r):
    a, b, c, d = (r.MD + .5, r.JA + .5, r.JD + .5, r.MA + .5)
    l, se = np.log(a * d / (b * c)), np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return np.exp(l), np.exp(l - 1.96 * se), np.exp(l + 1.96 * se)


# ------------------------------------------------------------------ odds-ratio figures
SETS = ["other diseases", "sb", "wellbeing_spectrum", "internalizing"]
avail = [(p, s, lab) for p, s, lab in POPS
         if os.path.exists(os.path.join(B, f"g_results_flip{s}", "fisher_2x2_subsets.tsv"))]
sub = {p: pd.read_csv(os.path.join(B, f"g_results_flip{s}", "fisher_2x2_subsets.tsv"), sep="\t")
       for p, s, _ in avail}


def or_plot(pops, exclusive, name):
    lines = []                                  # (set, pop, subset)
    for g in SETS:
        for p, _, _ in pops:
            lines.append((g, p, "all"))
            if exclusive and g != "other diseases":
                lines.append((g, p, "exclusive"))
    per = {g: sum(1 for l in lines if l[0] == g) for g in SETS}
    fig, ax = plt.subplots(figsize=(4.6, 0.9 + 0.2 * len(lines)))
    y, ticks, out = 0.0, [], []
    for i, g in enumerate(SETS):
        top = y
        for (g2, p, sb) in [l for l in lines if l[0] == g]:
            r = sub[p][(sub[p]["set"] == g) & (sub[p]["subset"] == sb)].iloc[0]
            filled = sb == "all"
            ax.plot([r.lo, r.hi], [y, y], color=COL[g], lw=1.6 if filled else 1.0,
                    ls="-" if filled else (0, (2, 1.5)), solid_capstyle="round", zorder=2)
            ax.plot(r.OR, y, marker=MARK[p], ms=6, ls="", zorder=3, mew=1.2,
                    color=COL[g] if filled else "white", mec="white" if filled else COL[g])
            lab = dict((q, l) for q, _, l in POPS)[p] + ("" if filled else ", exclusive loci")
            ax.text(1.02, y, f"{r.OR:.2f}  {lab}", va="center", ha="left", fontsize=6.5, color=TEXT2,
                    transform=ax.get_yaxis_transform(), clip_on=False)
            out.append(dict(set=g, pop=p, subset=sb, OR=r.OR, lo=r.lo, hi=r.hi, n=int(r.n)))
            y += 1
        if i % 2 == 0:
            ax.axhspan(top - 0.5, y - 0.5, color="#f5f5f5", zorder=0, lw=0)
        ticks.append((top + y - 1) / 2)
        y += 0.5
    ax.axvline(1, color=TEXT2, lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(0.2, 6)
    ax.set_xticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
    ax.minorticks_off()
    od = pd.DataFrame(out).query("subset == 'all'")
    nmax = (od[od["pop"] == "eur"] if (od["pop"] == "eur").any() else od).groupby("set")["n"].max()  # European n, as in the tables
    ax.set_yticks(ticks, [f"{SHORT[g]}\n(n = {nmax[g]:,})" for g in SETS], fontsize=7.5)
    ax.set_ylim(y - 0.5, -1.3)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.text(0.95, -1.0, "← risk independent of frequency", fontsize=6.5, color=TEXT2, ha="right", va="center")
    ax.text(1.05, -1.0, "risk alleles kept rare →", fontsize=6.5, color=TEXT2, ha="left", va="center")
    ax.set_xlabel("Joint allele-state odds ratio (95% CI)")
    fig.tight_layout()
    save(fig, name)
    return pd.DataFrame(out)


main = or_plot([q for q in avail if q[0] in ("eur", "afr")], True, "Fig2_odds_ratio")
allp = or_plot(avail, False, "FigS_odds_ratio_populations")
pd.concat([main.assign(fig="main"), allp.assign(fig="supp")]).to_csv(
    os.path.join(B, "results_tex", "fig_odds_ratio.tsv"), sep="\t", index=False)

# ------------------------------------------------------------------ Fig. S1
qc = pd.read_csv(os.path.join(B, "g_sets_flip", "study_qc.tsv"), sep="\t")
qx = pd.read_csv(os.path.join(B, "g_sets_flip", "study_qc_cross_trait.tsv"), sep="\t")
sl = pd.read_csv(os.path.join(B, "g_results_flip", "shared_loci.tsv"), sep="\t")
q = pd.concat([qc.assign(check="within"), qx.assign(check="related")])
q = q[q["n_comparisons"] >= 5]
# one entry per study: the check that classified it (inverted first), else the larger check
q["bad"] = q["action"] != "keep"
q = q.sort_values(["bad", "n_comparisons"], ascending=False).drop_duplicates(["trait", "study"])
TR = {"SWB": "Well-being", "NEU": "Neuroticism", "DEPS": "Depressive symptoms",
      "MDD": "Major depression", "ANX": "Anxiety", "PTSD": "PTSD", "SCZ": "Schizophrenia",
      "BIP": "Bipolar disorder", "ASD": "Autism", "ADHD": "ADHD", "AN": "Anorexia nervosa",
      "OCD": "OCD"}
order = [t for t in TR if t in set(q["trait"])]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axs[0]
rng = np.random.default_rng(1)
for i, t in enumerate(order):
    d = q[q["trait"] == t]
    ok = d[~d["bad"]]
    ax.scatter(ok["concordance"], i + rng.uniform(-0.18, 0.18, len(ok)), s=14, color="#84b9f3",
               edgecolor="white", linewidth=0.5, zorder=3)
    bad = d[d["bad"]].sort_values("study")
    for j, r in enumerate(bad.itertuples()):
        y = i + (j - (len(bad) - 1) / 2) * 0.34
        ax.scatter(r.concordance, y, s=22, color="#dc3c3d", edgecolor="white", linewidth=0.5, zorder=4)
        ax.text(r.concordance + 0.04, y, f"{r.study} (0/{int(r.n_comparisons)})",
                va="center", fontsize=6, color=TEXT)
ax.axvline(0.2, color=TEXT2, lw=0.6, ls=":")
ax.set_yticks(range(len(order)), [TR[t] for t in order], fontsize=7)
ax.set_ylim(len(order) - 0.5, -0.5)
ax.set_xlim(-0.03, 1.05)
ax.set_xlabel("Concordance of the study's risk allele\nwith other studies / related traits")
ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color=GRID, lw=0.5)
ax.set_title("Each dot: one study (≥ 5 shared SNPs)", loc="left", color=TEXT, fontsize=8)
ax.text(-0.16, 1.04, "a", transform=ax.transAxes, fontsize=10, fontweight="bold")
ax = axs[1]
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
ax.set_xlabel("Shared SNPs with the same risk allele\n(after correction)")
ax.set_title("Concordance between groups", loc="left", color=TEXT, fontsize=8)
ax.text(-0.12, 1.04, "b", transform=ax.transAxes, fontsize=10, fontweight="bold")
fig.tight_layout()
save(fig, "FigS1_direction_qc")
