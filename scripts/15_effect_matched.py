#!/usr/bin/env python3
"""Effect-size-matched comparison of psychiatric disorders with other diseases.

Case-control traits only (effect = |log OR|). For every lead SNP the joint
allele state is classified as in 07/09 (derived allele minor or major x risk
allele derived or ancestral). Logistic regression of "risk allele is derived"
on the derived-allele stratum (DAF > 0.5), allowing the stratum effect to
differ between effect-size bins (quintiles of |log OR| over all SNPs), plus
an interaction stratum x psychiatric. The interaction is the difference in
log odds ratio between psychiatric and other-disease loci of the same effect
size. Also reports the odds ratio per effect-size bin.

Usage : python3 15_effect_matched.py --sets ../g_sets_ss --annotation ../annotation_ss_all.tsv \
            --leads ../ss_sets/ss_trait_leads.tsv --out ../g_results_ss [--pop eur]
Output: <out>/effect_matched.tsv, <out>/effect_bins.tsv
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--sets", required=True)
ap.add_argument("--annotation", required=True)
ap.add_argument("--leads", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--pop", default="eur")
ap.add_argument("--bins", type=int, default=5)
args = ap.parse_args()

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
src = open(os.path.join(here, "08_trait_vs_diseases.py")).read()
src = src[:src.index("trt = resolve(")]
ns = {"__file__": os.path.join(here, "08_trait_vs_diseases.py")}
argv = sys.argv
sys.argv = [argv[0], "--sets", args.sets, "--annotation", args.annotation, "--out", args.out, "--pop", args.pop]
exec(compile(src, "08_trait_vs_diseases.py", "exec"), ns)
resolve, rd, lrt = ns["resolve"], ns["rd"], ns["lrt"]

leads = pd.read_csv(args.leads, sep="\t", usecols=["trait", "rsid", "abs_effect", "effect_scale"])
grp = resolve(rd("group_snps.tsv"))
ref = resolve(rd("reference_snps.tsv"))
d = pd.concat([grp.assign(psych=1), ref.assign(psych=0)])
d = d.merge(leads, on=["trait", "rsid"], how="left")
d = d[(d["effect_scale"] == "logOR") & d["abs_effect"].notna()].copy()
# psychiatric disorders with case-control effects: internalizing, schizophrenia-bipolar
SETS = {"internalizing + schizophrenia-bipolar": ["internalizing", "sb"],
        "internalizing": ["internalizing"], "schizophrenia-bipolar": ["sb"],
        "all psychiatric disorders": ["internalizing", "sb", "neurodevelopmental", "compulsive"]}
d["ebin"] = pd.qcut(d["abs_effect"], args.bins, labels=False)
edges = d.groupby("ebin")["abs_effect"].agg(["min", "max"])


def odds(x):
    c = x["cls"].value_counts()
    a, b, cc, e = (c.get("MD", 0) + .5, c.get("JA", 0) + .5, c.get("JD", 0) + .5, c.get("MA", 0) + .5)
    l, se = np.log(a * e / (b * cc)), np.sqrt(1 / a + 1 / b + 1 / cc + 1 / e)
    return np.exp(l), np.exp(l - 1.96 * se), np.exp(l + 1.96 * se), len(x)


rows, binrows = [], []
for name, groups in SETS.items():
    x = d[(d["psych"] == 0) | d["group"].isin(groups)].copy()
    y = x["der"].to_numpy(float)
    hi = x["high"].to_numpy(float)
    ps = x["psych"].to_numpy(float)
    B = pd.get_dummies(x["ebin"].astype(int), drop_first=True).to_numpy(float)
    base = np.column_stack([np.ones(len(x)), hi, ps, B, B * hi[:, None]])
    X0 = base
    X1 = np.column_stack([base, hi * ps])
    p_adj, b_adj = lrt(y, X0, X1)
    # unadjusted interaction for comparison
    U0 = np.column_stack([np.ones(len(x)), hi, ps])
    p_un, b_un = lrt(y, U0, np.column_stack([U0, hi * ps]))
    rows.append(dict(comparison=f"{name} vs other diseases", pop=args.pop,
                     n_psych=int(ps.sum()), n_other=int((1 - ps).sum()),
                     median_effect_psych=x.loc[x["psych"] == 1, "abs_effect"].median(),
                     median_effect_other=x.loc[x["psych"] == 0, "abs_effect"].median(),
                     ratio_of_OR_unadjusted=np.exp(b_un), p_unadjusted=p_un,
                     ratio_of_OR_effect_matched=np.exp(b_adj), p_effect_matched=p_adj))
    if name == "internalizing + schizophrenia-bipolar":
        for b, sub in x.groupby("ebin"):
            for lab, s in (("psychiatric", sub[sub["psych"] == 1]), ("other diseases", sub[sub["psych"] == 0])):
                o, lo, hi_, n = odds(s)
                binrows.append(dict(pop=args.pop, bin=int(b) + 1, effect_min=edges.loc[b, "min"],
                                    effect_max=edges.loc[b, "max"], set=lab, n=n, OR=o, lo=lo, hi=hi_))
res = pd.DataFrame(rows)
res.to_csv(os.path.join(args.out, "effect_matched.tsv"), sep="\t", index=False)
pd.DataFrame(binrows).to_csv(os.path.join(args.out, "effect_bins.tsv"), sep="\t", index=False)
pd.set_option("display.width", 220)
print(res.round(4).to_string(index=False))
print(pd.DataFrame(binrows).round(3).to_string(index=False))
