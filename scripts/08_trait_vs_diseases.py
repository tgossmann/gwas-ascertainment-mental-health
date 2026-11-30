#!/usr/bin/env python3
"""Each psychiatric / well-being trait against the 91 other diseases, using
the share of derived risk alleles within each derived-allele-frequency stratum
(DAF < 0.5 and DAF > 0.5; see 07_joint_state.py).

Three comparisons per stratum:
  1. per trait: its share, and its percentile among the reference diseases
     (diseases with >= --min-snps SNPs in that stratum);
  2. per trait: SNP-level logistic regression, risk-derived ~ trait vs all
     reference SNPs, adjusted for DAF bin (likelihood-ratio test, 1 df);
  3. all psychiatric/well-being traits vs all other diseases, with disease as
     the unit (Mann-Whitney on per-disease shares) and SNP-level pooled
     logistic regression (psychiatric vs other, DAF-bin adjusted).

Pooled sets are re-pruned (one SNP per 500 kb) so that loci shared between\ngroups count once.\n\nUsage : python3 08_trait_vs_diseases.py --sets ../g_sets_flip --annotation ../annotation.tsv \
            --out ../g_results_flip [--pop eur]
Output: <out>/trait_vs_diseases.tsv, <out>/psych_vs_diseases.tsv
"""
import argparse
import os
import numpy as np
import pandas as pd
from scipy import stats
from common import prune_by_distance

ap = argparse.ArgumentParser()
ap.add_argument("--sets", required=True)
ap.add_argument("--annotation", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--pop", default="eur")
ap.add_argument("--min-snps", type=int, default=20)
args = ap.parse_args()
AF = f"af_{args.pop}_alt"
COMP = str.maketrans("ACGT", "TGCA")
ann = pd.read_csv(args.annotation, sep="\t", dtype=str).drop_duplicates("rsid")


def resolve(df):
    """Same rules as 03_analyse.py: risk allele, its frequency, DAF, state."""
    d = df.merge(ann, on="rsid", how="left")
    d = d[d["ref"].notna() & d["alt"].notna() & d[AF].notna()].copy()
    d["af_alt"] = d[AF].astype(float)
    pal = (d["ref"] + d["alt"]).isin(["AT", "TA", "CG", "GC"])
    rep = d["allele"].astype(str).copy()
    off = (rep != d["ref"]) & (rep != d["alt"]) & ~pal
    rep[off] = rep[off].str.translate(COMP)
    ok = (rep == d["ref"]) | (rep == d["alt"])
    d, rep = d[ok].copy(), rep[ok]
    other = np.where(rep == d["ref"], d["alt"], d["ref"])
    d["liab"] = np.where(d["liab_is_reported"].astype(str) == "True", rep, other)
    d["liab_freq"] = np.where(d["liab"] == d["alt"], d["af_alt"], 1 - d["af_alt"])
    anc = d["ancestral"].isin(list("ACGT")) & ((d["ancestral"] == d["ref"]) | (d["ancestral"] == d["alt"]))
    d = d[anc & (d["liab_freq"] > 0) & (d["liab_freq"] < 1) & (d["liab_freq"] != 0.5)].copy()
    d["daf"] = np.where(d["ancestral"] == d["alt"], 1 - d["af_alt"], d["af_alt"])
    d = d[d["daf"] != 0.5].copy()
    minor = d["liab_freq"] < 0.5
    der = d["liab"] != d["ancestral"]
    d["cls"] = np.select([minor & der, minor & ~der, ~minor & der], ["MD", "MA", "JD"], "JA")
    d["high"] = d["daf"] > 0.5
    d["der"] = der.astype(float)
    d["daf_bin"] = np.minimum((d["daf"] / 0.05).astype(int), 19)
    return d



def rd(name):
    return pd.read_csv(os.path.join(args.sets, name), sep="\t", dtype={"rsid": str, "chr": str})


def lrt(y, X0, X1):
    """Likelihood-ratio test of nested logistic models (IRLS)."""
    def ll(X):
        b = np.zeros(X.shape[1])
        for _ in range(50):
            p = 1 / (1 + np.exp(-X @ b))
            W = p * (1 - p) + 1e-9
            step = np.linalg.solve(X.T @ (X * W[:, None]) + 1e-8 * np.eye(X.shape[1]), X.T @ (y - p))
            b += step
            if np.abs(step).max() < 1e-8:
                break
        p = np.clip(1 / (1 + np.exp(-X @ b)), 1e-12, 1 - 1e-12)
        return (y * np.log(p) + (1 - y) * np.log(1 - p)).sum(), b
    l0, _ = ll(X0)
    l1, b = ll(X1)
    return stats.chi2.sf(2 * (l1 - l0), X1.shape[1] - X0.shape[1]), b[-1]


def design(d, flag):
    bins = pd.get_dummies(d["daf_bin"].astype(int), drop_first=True).to_numpy(float)
    X0 = np.column_stack([np.ones(len(d)), bins])
    return X0, np.column_stack([X0, flag])


trt = resolve(rd("trait_snps.tsv"))
ref = resolve(rd("reference_snps.tsv"))
cfg = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config", "traits.tsv"), sep="\t")
STRATA = {"low": lambda d: d[~d["high"]], "high": lambda d: d[d["high"]]}

refshare = {s: f(ref).groupby("trait")["der"].agg(["mean", "size"]) for s, f in STRATA.items()}
refshare = {s: t[t["size"] >= args.min_snps]["mean"] for s, t in refshare.items()}

rows = []
for r in cfg.itertuples():
    d = trt[trt["trait"] == r.trait]
    row = dict(trait=r.trait, group=r.group)
    for s, f in STRATA.items():
        x = f(d)
        row[f"n_{s}"] = len(x)
        if len(x) < 10:
            continue
        row[f"share_{s}"] = x["der"].mean()
        row[f"pct_among_ref_{s}"] = (refshare[s] < x["der"].mean()).mean()
        both = pd.concat([x, f(ref)])
        y = both["der"].to_numpy(float)
        flag = np.r_[np.ones(len(x)), np.zeros(len(f(ref)))]
        row[f"p_vs_ref_{s}"], row[f"logodds_vs_ref_{s}"] = lrt(y, *design(both, flag))
    rows.append(row)
res = pd.DataFrame(rows)
res.to_csv(os.path.join(args.out, "trait_vs_diseases.tsv"), sep="\t", index=False)

# all psychiatric / well-being traits vs other diseases
grp = resolve(rd("group_snps.tsv"))
# loci shared between groups would be counted twice: re-prune the pooled sets
pooled_all = prune_by_distance(grp)
pooled_wi = prune_by_distance(grp[grp["group"].isin(["wellbeing_spectrum", "internalizing"])])
out = []
for s, f in STRATA.items():
    for label, sel in (("all psychiatric and well-being", pooled_all),
                       ("well-being spectrum + internalizing", pooled_wi)):
        x, o = f(sel), f(ref)
        both = pd.concat([x, o])
        p, b = lrt(both["der"].to_numpy(float), *design(both, np.r_[np.ones(len(x)), np.zeros(len(o))]))
        out.append(dict(stratum=s, set=label, n=len(x), share=x["der"].mean(), ref_share=o["der"].mean(),
                        p_snp_level=p, logodds=b))
    ps = res[f"share_{s}"].dropna() if f"share_{s}" in res else pd.Series(dtype=float)
    ps = ps[res.loc[ps.index, f"n_{s}"] >= args.min_snps]
    mw = stats.mannwhitneyu(ps, refshare[s]).pvalue
    out.append(dict(stratum=s, set=f"per-disease shares: {len(ps)} psychiatric traits vs {len(refshare[s])} other diseases",
                    n=len(ps), share=ps.median(), ref_share=refshare[s].median(), p_mannwhitney=mw))
pd.DataFrame(out).to_csv(os.path.join(args.out, "psych_vs_diseases.tsv"), sep="\t", index=False)
pd.set_option("display.width", 220)
print(res.round(3).to_string(index=False))
print(pd.DataFrame(out).round(3).to_string(index=False))
