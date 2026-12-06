#!/usr/bin/env python3
"""Excess of minor risk alleles at low-frequency lead SNPs (MAF < 5%), psychiatric vs
other diseases (v11; revised v26 after internal review).

Lead SNPs with European minor allele frequency < 5% (case-control traits). Excess =
minor - expectation, the expectation computed from observed effects or from
winner's-curse-corrected effects (conditional-likelihood mean, 22_matched_spectrum.py).

v26 changes
  * psychiatric lead SNPs are clumped jointly across the four psychiatric groups
    (lowest p within +-500 kb kept), as the other diseases are across diseases;
  * one weighting on both sides: each trait weighted equally (primary; traits with
    at least MIN_SNPS low-frequency lead SNPs); SNP-pooled on both sides as sensitivity;
  * trait-level permutation test: psychiatric vs other trait labels permuted
    (exhaustive), statistic = difference of the trait means of the excess, at
    MAF < 5% and over all frequencies.
Block bootstrap over 5-Mb blocks (10,000 replicates) for the SNP-level intervals.

Usage : python3 24_rare_check.py --out ../results_tex
"""
import argparse
import itertools
import os
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="../results_tex")
ap.add_argument("--boot", type=int, default=10000)
a = ap.parse_args()
rng = np.random.default_rng(24)
LARGE = ["SCZ", "BIP", "MDD", "ADHD", "ANX", "PTSD"]
PSY = ["INT", "SB", "ND", "COMP"]
MIN_SNPS = 5
WIN = 500_000


def clump(x):
    """Greedy clumping by p within +-WIN on the same chromosome (GRCh38)."""
    x = x.sort_values("p")
    keep, taken = [], {}
    for i, r in zip(x.index, x.itertuples()):
        lst = taken.setdefault(r.chr, [])
        if all(abs(r.pos - q) > WIN for q in lst):
            keep.append(i)
            lst.append(r.pos)
    return x.loc[keep]


def pv(p):
    return "<0.001" if p < 0.001 else (f"{p:.2f}" if p >= 0.1 else f"{p:.3g}")


def pp(x):
    return f"{100 * x:+.1f}".replace("-", "$-$")


rows, perm_rows, trait_rows = [], [], []
for pop, plab in (("eur", "European"), ("afr", "African")):
    full = pd.read_csv(os.path.join(a.out, f"v8_matched_snps_{pop}.tsv.gz"), sep="\t")
    full = full[full["effect_scale"] == "logOR"].dropna(subset=["minor"])
    psy_all = clump(full[full["set"].isin(PSY)])
    ref_all = full[full["set"] == "ref"]
    d_psy = psy_all[psy_all["maf"] < 0.05]
    d_ref = ref_all[ref_all["maf"] < 0.05]
    d = pd.concat([d_psy, d_ref])
    blocks = sorted(d["block"].unique())
    bi = {b: i for i, b in enumerate(blocks)}
    W = np.stack([np.bincount(r, minlength=len(blocks)) for r in
                  rng.integers(0, len(blocks), size=(a.boot, len(blocks)))]).astype(float)

    def boot(x, col, eq):
        """Bootstrap distribution of the mean (eq: mean of trait means)."""
        parts = [y for _, y in x.groupby("trait")] if eq else [x]
        out = []
        for y in parts:
            idx = y["block"].map(bi).to_numpy()
            n = np.bincount(idx, minlength=len(blocks)).astype(float)
            s = np.bincount(idx, weights=y[col].to_numpy(), minlength=len(blocks))
            with np.errstate(invalid="ignore", divide="ignore"):
                out.append((W @ s) / (W @ n))
        return np.nanmean(out, axis=0)

    def point(x, col, eq):
        return np.mean([y[col].mean() for _, y in x.groupby("trait")]) if eq else x[col].mean()

    def eligible(x):
        c = x["trait"].value_counts()
        return x[x["trait"].isin(c[c >= MIN_SNPS].index)]

    for sub in ("all", "large"):
        xp = d_psy if sub == "all" else d_psy[d_psy["trait"].isin(LARGE)]
        for weighting in ("trait", "snp"):
            eq = weighting == "trait"
            xpp, xrr = (eligible(xp), eligible(d_ref)) if eq else (xp, d_ref)
            for col in ("excess", "excess_c"):
                dist = boot(xpp, col, eq) - boot(xrr, col, eq)
                obs = point(xpp, col, eq) - point(xrr, col, eq)
                p = min(1.0, 2 * min(np.nanmean(dist <= 0), np.nanmean(dist >= 0)) + 1 / a.boot)
                rows.append(dict(pop=pop, subset=sub, weighting=weighting,
                                 expectation="observed" if col == "excess" else "corrected",
                                 n=len(xpp), n_traits=xpp["trait"].nunique(), n_ref=len(xrr),
                                 n_ref_traits=xrr["trait"].nunique(),
                                 f=point(xpp, "minor", eq), e=point(xpp, col.replace("excess", "exp"), eq),
                                 x_psy=point(xpp, col, eq), x_ref=point(xrr, col, eq),
                                 f_ref=point(xrr, "minor", eq), e_ref=point(xrr, col.replace("excess", "exp"), eq),
                                 d=obs, lo=np.nanpercentile(dist, 2.5), hi=np.nanpercentile(dist, 97.5), p=p,
                                 traits=", ".join(f"{t}:{n}" for t, n in xpp["trait"].value_counts().items())))

    # per-trait excess at MAF < 5% (for Fig. 4a)
    for setname, X in (("psychiatric", d_psy), ("other", d_ref)):
        for t, y in X.groupby("trait"):
            trait_rows.append(dict(pop=pop, side=setname, trait=t, n=len(y), minor=y["minor"].mean(),
                                   exp=y["exp_c"].mean(), excess=y["excess"].mean(), excess_c=y["excess_c"].mean()))

    # trait-level permutation test (exhaustive over label assignments)
    for scope, (P, R) in (("maf<5%", (d_psy, d_ref)), ("all frequencies", (psy_all, ref_all))):
        for col in ("excess", "excess_c"):
            tp = P.groupby("trait")[col].agg(["mean", "size"])
            tr = R.groupby("trait")[col].agg(["mean", "size"])
            tp, tr = tp[tp["size"] >= MIN_SNPS], tr[tr["size"] >= MIN_SNPS]
            vals = np.concatenate([tp["mean"].to_numpy(), tr["mean"].to_numpy()])
            k = len(tp)
            obs = vals[:k].mean() - vals[k:].mean()
            stat = []
            for comb in itertools.combinations(range(len(vals)), k):
                m = np.zeros(len(vals), bool)
                m[list(comb)] = True
                stat.append(vals[m].mean() - vals[~m].mean())
            stat = np.array(stat)
            p = np.mean(np.abs(stat) >= abs(obs) - 1e-12)
            perm_rows.append(dict(pop=pop, scope=scope, expectation="observed" if col == "excess" else "corrected",
                                  n_psy_traits=k, n_ref_traits=len(tr), d=obs, p=p, n_perm=len(stat),
                                  psy=", ".join(f"{t}:{100 * v:+.1f}" for t, v in tp["mean"].items()),
                                  ref=", ".join(f"{t}:{100 * v:+.1f}" for t, v in tr["mean"].items())))

r = pd.DataFrame(rows)
pr = pd.DataFrame(perm_rows)
r.to_csv(os.path.join(a.out, "v26_lowfreq_check.tsv"), sep="\t", index=False)
pr.to_csv(os.path.join(a.out, "v26_trait_permutation.tsv"), sep="\t", index=False)
pd.DataFrame(trait_rows).to_csv(os.path.join(a.out, "v26_lowfreq_traits.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250)
print(r.drop(columns="traits").round(4).to_string())
print(r[["pop", "subset", "weighting", "traits"]].drop_duplicates().to_string())
print(pr.round(4).to_string())

# ---------------------------------------------------------------- table (Supplementary Table 4)
lines = []
for sub, slab in (("all", "All psychiatric case-control GWAS"), ("large", "Six large GWAS$^a$")):
    for weighting, wlab in (("trait", "traits weighted equally"), ("snp", "lead SNPs pooled")):
        for ex, elab in (("observed", "observed effects"), ("corrected", "corrected effects")):
            cells = []
            for pop in ("eur", "afr"):
                x = r[(r["pop"] == pop) & (r["subset"] == sub) & (r["weighting"] == weighting)
                      & (r["expectation"] == ex)].iloc[0]
                cells += [f"{x.n} ({x.n_traits})", f"{100 * x.f:.1f} / {100 * x.e:.1f}",
                          f"{pp(x.d)} ({pp(x.lo).replace('+', '')} to {pp(x.hi).replace('+', '')})", pv(x.p)]
            lines.append(f"{slab}, {wlab}, {elab} & " + " & ".join(cells) + r" \\")
        lines.append(r"\addlinespace")
open(os.path.join(a.out, "table_v26_lowfreq.tex"), "w").write("\n".join(lines[:-1]) + "\n")

# ---------------------------------------------------------------- macros
with open(os.path.join(a.out, "v26_lowfreq_numbers.tex"), "w") as f:
    def w(k, v):
        f.write(f"\\providecommand{{\\{k}}}{{}}\\renewcommand{{\\{k}}}{{{v}}}\n")
    for x in r.itertuples():
        k = (f"ZLow{x.subset.capitalize()}{x.weighting.capitalize()}{x.expectation.capitalize()}"
             f"{'Eur' if x.pop == 'eur' else 'Afr'}")
        w(k, pp(x.d))
        w(k + "P", pv(x.p))
        w(k + "N", str(x.n))
        w(k + "NT", str(x.n_traits))
        w(k + "Lo", pp(x.lo).replace("+", ""))
        w(k + "Hi", pp(x.hi).replace("+", ""))
        w(k + "F", f"{100 * x.f:.1f}")
        w(k + "E", f"{100 * x.e:.1f}")
        w(k + "XRef", pp(x.x_ref))
        w(k + "XPsy", pp(x.x_psy))
        w(k + "FRef", f"{100 * x.f_ref:.1f}")
        w(k + "ERef", f"{100 * x.e_ref:.1f}")
    for x in pr.itertuples():
        k = (f"ZPerm{'Low' if x.scope.startswith('maf') else 'All'}{x.expectation.capitalize()}"
             f"{'Eur' if x.pop == 'eur' else 'Afr'}")
        w(k, pp(x.d))
        w(k + "P", pv(x.p))
        w(k + "K", f"{x.n_psy_traits} vs {x.n_ref_traits}")
