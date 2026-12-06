#!/usr/bin/env python3
"""Sensitivity of the low-frequency psychiatric excess (v28).

Primary statistic as in 24_rare_check.py: psychiatric minus other-disease excess of
minor risk alleles over the discovery expectation (winner's-curse-corrected effects),
traits weighted equally (traits with >= 5 low-frequency lead SNPs), psychiatric lead
SNPs clumped jointly. Recomputed
  (a) at stricter discovery thresholds, p < 1e-6 and p < 5e-8 (lead SNPs, expectation
      and correction recomputed at that threshold by 22_matched_spectrum.py --thr);
  (b) at minor allele frequency thresholds of 2.5%, 5%, 7.5% and 10%;
  (c) leaving out each trait in turn (psychiatric and other diseases).
For each: block-bootstrap 95% CI (5-Mb blocks, 10,000 replicates) and the exhaustive
trait-label permutation p.

Inputs : results_tex/{v8,v11t6,v11t8}_matched_snps_{eur,afr}.tsv.gz
Outputs: results_tex/v28_lowfreq_sensitivity.tsv, v28_sens_numbers.tex,
         figures/FigS_v28_lowfreq_sensitivity.{pdf,png}

Usage : python3 27_lowfreq_sensitivity.py --out ../results_tex --fig ../figures
"""
import argparse
import itertools
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="../results_tex")
ap.add_argument("--fig", default="../figures")
ap.add_argument("--boot", type=int, default=10000)
a = ap.parse_args()
PSY = ["INT", "SB", "ND", "COMP"]
MIN_SNPS = 5
WIN = 500_000
COL = "excess_c"


def clump(x):
    x = x.sort_values("p")
    keep, taken = [], {}
    for i, r in zip(x.index, x.itertuples()):
        lst = taken.setdefault(r.chr, [])
        if all(abs(r.pos - q) > WIN for q in lst):
            keep.append(i)
            lst.append(r.pos)
    return x.loc[keep]


def load(tag, pop):
    full = pd.read_csv(os.path.join(a.out, f"{tag}_matched_snps_{pop}.tsv.gz"), sep="\t")
    full = full[full["effect_scale"] == "logOR"].dropna(subset=["minor"])
    return clump(full[full["set"].isin(PSY)]), full[full["set"] == "ref"]


def eligible(x):
    c = x["trait"].value_counts()
    return x[x["trait"].isin(c[c >= MIN_SNPS].index)]


def analyse(P, R, seed):
    """Trait-weighted difference, bootstrap CI and permutation p."""
    P, R = eligible(P), eligible(R)
    if P["trait"].nunique() < 2 or R["trait"].nunique() < 2:
        return None
    rng = np.random.default_rng(seed)
    d = pd.concat([P, R])
    blocks = sorted(d["block"].unique())
    bi = {b: i for i, b in enumerate(blocks)}
    W = np.stack([np.bincount(r, minlength=len(blocks)) for r in
                  rng.integers(0, len(blocks), size=(a.boot, len(blocks)))]).astype(float)

    def boot(x):
        out = []
        for _, y in x.groupby("trait"):
            idx = y["block"].map(bi).to_numpy()
            n = np.bincount(idx, minlength=len(blocks)).astype(float)
            s = np.bincount(idx, weights=y[COL].to_numpy(), minlength=len(blocks))
            with np.errstate(invalid="ignore", divide="ignore"):
                out.append((W @ s) / (W @ n))
        return np.nanmean(out, axis=0)

    tp, tr = P.groupby("trait")[COL].mean(), R.groupby("trait")[COL].mean()
    obs = tp.mean() - tr.mean()
    dist = boot(P) - boot(R)
    p_boot = min(1.0, 2 * min(np.nanmean(dist <= 0), np.nanmean(dist >= 0)) + 1 / a.boot)
    vals = np.concatenate([tp.to_numpy(), tr.to_numpy()])
    k = len(tp)
    stat = []
    for comb in itertools.combinations(range(len(vals)), k):
        m = np.zeros(len(vals), bool)
        m[list(comb)] = True
        stat.append(vals[m].mean() - vals[~m].mean())
    p_perm = float(np.mean(np.abs(np.array(stat)) >= abs(obs) - 1e-12))
    return dict(n_psy=len(P), k_psy=k, n_ref=len(R), k_ref=len(tr), d=obs,
                lo=np.nanpercentile(dist, 2.5), hi=np.nanpercentile(dist, 97.5),
                p_boot=p_boot, p_perm=p_perm, n_perm=len(stat))


def analyse_pooled(P, R, seed):
    """Lead SNPs pooled on both sides (no trait weighting): difference and bootstrap CI."""
    rng = np.random.default_rng(seed)
    d = pd.concat([P, R])
    blocks = sorted(d["block"].unique())
    bi = {b: i for i, b in enumerate(blocks)}
    W = np.stack([np.bincount(r, minlength=len(blocks)) for r in
                  rng.integers(0, len(blocks), size=(a.boot, len(blocks)))]).astype(float)

    def boot(y):
        idx = y["block"].map(bi).to_numpy()
        n = np.bincount(idx, minlength=len(blocks)).astype(float)
        s = np.bincount(idx, weights=y[COL].to_numpy(), minlength=len(blocks))
        with np.errstate(invalid="ignore", divide="ignore"):
            return (W @ s) / (W @ n)

    obs = P[COL].mean() - R[COL].mean()
    dist = boot(P) - boot(R)
    p_boot = min(1.0, 2 * min(np.nanmean(dist <= 0), np.nanmean(dist >= 0)) + 1 / a.boot)
    return dict(n_psy=len(P), k_psy=P["trait"].nunique(), n_ref=len(R), k_ref=R["trait"].nunique(), d=obs,
                lo=np.nanpercentile(dist, 2.5), hi=np.nanpercentile(dist, 97.5),
                p_boot=p_boot, p_perm=np.nan, n_perm=0)


rows = []
for pop in ("eur", "afr"):
    base = {t: load(t, pop) for t in ("v8", "v11t6", "v11t8")}
    # (a) thresholds
    for tag, lab in (("v8", "p < 1e-5"), ("v11t6", "p < 1e-6"), ("v11t8", "p < 5e-8")):
        P, R = base[tag]
        res = analyse(P[P["maf"] < 0.05], R[R["maf"] < 0.05], 27)
        if res:
            rows.append(dict(pop=pop, analysis="threshold", setting=lab, **res))
        res = analyse_pooled(P[P["maf"] < 0.05], R[R["maf"] < 0.05], 27)
        rows.append(dict(pop=pop, analysis="threshold_pooled", setting=lab, **res))
    # (b) MAF thresholds
    P, R = base["v8"]
    for m in (0.025, 0.05, 0.075, 0.10):
        res = analyse(P[P["maf"] < m], R[R["maf"] < m], 27)
        if res:
            rows.append(dict(pop=pop, analysis="maf", setting=f"MAF < {100 * m:g}%", **res))
    # (c) leave one trait out
    P5, R5 = P[P["maf"] < 0.05], R[R["maf"] < 0.05]
    for t in sorted(eligible(P5)["trait"].unique()):
        res = analyse(P5[P5["trait"] != t], R5, 27)
        rows.append(dict(pop=pop, analysis="loo_psy", setting=f"without {t}", **res))
    for t in sorted(eligible(R5)["trait"].unique()):
        res = analyse(P5, R5[R5["trait"] != t], 27)
        rows.append(dict(pop=pop, analysis="loo_ref", setting=f"without {t}", **res))

r = pd.DataFrame(rows)
r.to_csv(os.path.join(a.out, "v28_lowfreq_sensitivity.tsv"), sep="\t", index=False)
pd.set_option("display.width", 220)
print(r.round(4).to_string())


# ---------------------------------------------------------------- macros
def pv(p):
    return "<0.001" if p < 0.001 else (f"{p:.2f}" if p >= 0.1 else f"{p:.3g}")


def pp(x):
    return f"{100 * x:+.1f}".replace("-", "$-$")


def fx(x):
    return f"{100 * x:.1f}"


mac = {}
for pop, PK in (("eur", "Eur"), ("afr", "Afr")):
    q = r[r["pop"] == pop]
    for tag, key in (("p < 1e-6", "Six"), ("p < 5e-8", "Gw")):
        x = q[(q["analysis"] == "threshold") & (q["setting"] == tag)]
        if len(x):
            x = x.iloc[0]
            mac[f"ZSensThr{key}{PK}"] = pp(x.d)
            mac[f"ZSensThr{key}{PK}P"] = pv(x.p_boot)
            mac[f"ZSensThr{key}{PK}Perm"] = pv(x.p_perm)
            mac[f"ZSensThr{key}{PK}N"] = f"{x.n_psy}"
            mac[f"ZSensThr{key}{PK}K"] = f"{x.k_psy}"
            mac[f"ZSensThr{key}{PK}KRef"] = f"{x.k_ref}"
    for tag, key in (("p < 1e-5", "Five"), ("p < 1e-6", "Six"), ("p < 5e-8", "Gw")):
        x = q[(q["analysis"] == "threshold_pooled") & (q["setting"] == tag)].iloc[0]
        mac[f"ZSensPool{key}{PK}"] = pp(x.d)
        mac[f"ZSensPool{key}{PK}Lo"] = pp(x.lo).replace("+", "")
        mac[f"ZSensPool{key}{PK}Hi"] = pp(x.hi).replace("+", "")
        mac[f"ZSensPool{key}{PK}P"] = pv(x.p_boot)
        mac[f"ZSensPool{key}{PK}N"] = f"{x.n_psy}"
    m = q[q["analysis"] == "maf"]
    mac[f"ZSensMafMin{PK}"], mac[f"ZSensMafMax{PK}"] = fx(m["d"].min()), fx(m["d"].max())
    mac[f"ZSensMafPmax{PK}"] = pv(m["p_boot"].max())
    for side, key in (("loo_psy", "Psy"), ("loo_ref", "Ref")):
        lo = q[q["analysis"] == side]
        mac[f"ZSensLoo{key}Min{PK}"], mac[f"ZSensLoo{key}Max{PK}"] = fx(lo["d"].min()), fx(lo["d"].max())
        mac[f"ZSensLoo{key}Pmax{PK}"] = pv(lo["p_boot"].max())
        mac[f"ZSensLoo{key}PermMax{PK}"] = pv(lo["p_perm"].max())
with open(os.path.join(a.out, "v28_sens_numbers.tex"), "w") as f:
    for k, v in mac.items():
        f.write(f"\\providecommand{{\\{k}}}{{}}\\renewcommand{{\\{k}}}{{{v}}}\n")

# ---------------------------------------------------------------- figure
plt.rcParams.update({"mathtext.default": "regular", "font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.linewidth": 0.6})
NAMES = {"p < 1e-5": "$p<10^{-5}$ (primary)", "p < 1e-6": "$p<10^{-6}$", "p < 5e-8": r"$p<5\times10^{-8}$",
         "MAF < 5%": "MAF < 5% (primary)"}
groups = [("threshold", "a   Discovery threshold, traits weighted equally"),
          ("threshold_pooled", "b   Discovery threshold, lead SNPs pooled"), ("maf", "c   Minor allele frequency threshold"),
          ("loo_psy", "d   Leaving out one psychiatric disorder"), ("loo_ref", "e   Leaving out one other disease")]
fig, axs = plt.subplots(len(groups), 1, figsize=(5.3, 9.4),
                        gridspec_kw=dict(height_ratios=[2.4, 3.2, 4.2, 8.2, 8.2], hspace=0.6), sharex=True)
for ax, (g, title) in zip(axs, groups):
    labels = list(dict.fromkeys(r[r["analysis"] == g]["setting"]))
    for j, (pop, mk, col, off) in enumerate((("eur", "o", "#191919", -0.17), ("afr", "s", "#e0457b", 0.17))):
        q = r[(r["analysis"] == g) & (r["pop"] == pop)].set_index("setting")
        for i, lab in enumerate(labels):
            if lab not in q.index:
                continue
            x = q.loc[lab]
            ax.errorbar(100 * x.d, i + off, xerr=[[100 * (x.d - x.lo)], [100 * (x.hi - x.d)]], fmt=mk,
                        color=col, ms=4, lw=0.9, capsize=0,
                        label=("European" if pop == "eur" else "African") if (i == 0 and ax is axs[0]) else None)
    ax.axvline(0, color="#888888", lw=0.6, ls=":")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels([NAMES.get(l, l).replace("without ", "without ") for l in labels])
    ax.invert_yaxis()
    ax.set_title(title, loc="left", fontsize=9, fontweight="bold")
    ax.tick_params(axis="y", length=0)
axs[-1].set_xlabel("Psychiatric minus other-disease excess (percentage points)")
axs[0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.25), ncol=2, frameon=False, handletextpad=0.3)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(a.fig, f"FigS_v28_lowfreq_sensitivity.{ext}"), dpi=300, bbox_inches="tight")
print(mac)
