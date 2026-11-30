#!/usr/bin/env python3
"""2x2 Fisher tests on the joint allele state of risk alleles.

Per set (group, pooled psychiatric loci, other diseases) the 2x2 table
                         risk = derived   risk = ancestral
  derived allele minor        MD               JA
  derived allele major        JD               MA
Fisher's exact test of this table asks whether the risk allele follows the
derived allele's frequency (risk = minor) rather than its state.
Odds ratio OR = (MD*MA)/(JA*JD): OR > 1 means risk alleles tend to be minor.

Comparisons with other diseases:
  - per stratum, Fisher 2x2: set vs other diseases x risk derived/ancestral
  - difference of the within-set ORs (Woolf test on log OR; 1 df)

Usage : python3 09_fisher_2x2.py --sets ../g_sets_flip --annotation ../annotation.tsv \
            --out ../g_results_flip [--pop eur]
Output: <out>/fisher_2x2.tsv
"""
import argparse
import importlib.util
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--sets", required=True)
ap.add_argument("--annotation", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--pop", default="eur")
args = ap.parse_args()

# reuse resolve() and the pooled sets of 08_trait_vs_diseases.py without running its analysis
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
src = open(os.path.join(here, "08_trait_vs_diseases.py")).read()
src = src[:src.index("trt = resolve(")]
ns = {"__file__": os.path.join(here, "08_trait_vs_diseases.py")}
sys.argv = [sys.argv[0], "--sets", args.sets, "--annotation", args.annotation,
            "--out", args.out, "--pop", args.pop]
exec(compile(src, "08_trait_vs_diseases.py", "exec"), ns)
resolve, rd = ns["resolve"], ns["rd"]
from common import prune_by_distance

grp = resolve(rd("group_snps.tsv"))
ref = resolve(rd("reference_snps.tsv"))
sets = {g: grp[grp["group"] == g] for g in ["wellbeing_spectrum", "internalizing", "sb", "neurodevelopmental"]}
sets["wellbeing_spectrum + internalizing"] = prune_by_distance(
    grp[grp["group"].isin(["wellbeing_spectrum", "internalizing"])])
sets["all psychiatric and well-being"] = prune_by_distance(grp)


def counts(d):
    c = d["cls"].value_counts()
    return {k: int(c.get(k, 0)) for k in ["MD", "JA", "JD", "MA"]}


def log_or(c):
    a, b, cc, d = (c["MD"] + .5, c["JA"] + .5, c["JD"] + .5, c["MA"] + .5)
    return np.log(a * d / (b * cc)), 1 / a + 1 / b + 1 / cc + 1 / d


cr = counts(ref)
lr, vr = log_or(cr)
rows = []
for name, d in list(sets.items()) + [("other diseases", ref)]:
    c = counts(d)
    orr, p = stats.fisher_exact([[c["MD"], c["JA"]], [c["JD"], c["MA"]]])
    row = dict(set=name, **c, OR=orr, p_within=p)
    if name != "other diseases":
        l, v = log_or(c)
        row["p_OR_vs_other"] = 2 * stats.norm.sf(abs(l - lr) / np.sqrt(v + vr))
        row["p_low_vs_other"] = stats.fisher_exact([[c["MD"], c["JA"]], [cr["MD"], cr["JA"]]])[1]
        row["p_high_vs_other"] = stats.fisher_exact([[c["JD"], c["MA"]], [cr["JD"], cr["MA"]]])[1]
    rows.append(row)
res = pd.DataFrame(rows)
res.to_csv(os.path.join(args.out, "fisher_2x2.tsv"), sep="\t", index=False)
pd.set_option("display.width", 200)
print(res.round(3).to_string(index=False))

# ---------------------------------------------------------------- subsets
# exclusive loci: no association of another trait group within 500 kb;
# transversions: no CpG-type mutation (all CpG mutations are transitions)
harm = rd("harmonised_all.tsv")
harm["chr"] = harm["chr"].astype(str).str.replace(r"\.0$", "", regex=True)
pos_by = {(g, c): np.sort(x["pos"].to_numpy()) for (g, c), x in harm.groupby(["group", "chr"])}


def shared(d, window=500_000):
    out = np.zeros(len(d), bool)
    for i, (g, c, p) in enumerate(zip(d["group"], d["chr"].astype(str).str.replace(r"\.0$", "", regex=True), d["pos"])):
        for (g2, c2), arr in pos_by.items():
            if g2 == g or c2 != c:
                continue
            j = np.searchsorted(arr, p)
            if (j < len(arr) and arr[j] - p <= window) or (j > 0 and p - arr[j - 1] <= window):
                out[i] = True
                break
    return out


def transversion(d):
    return ~(d["ref"] + d["alt"]).isin(["CT", "TC", "GA", "AG"])


sub_rows = []
for name, d in [(g, sets[g]) for g in ["wellbeing_spectrum", "internalizing", "sb", "neurodevelopmental"]] + \
               [("other diseases", ref)]:
    subsets = {"all": d, "transversions": d[transversion(d)], "transitions": d[~transversion(d)]}
    if name != "other diseases":
        subsets["exclusive"] = d[~shared(d)]
    for sub, x in subsets.items():
        c = counts(x)
        l, v = log_or(c)
        sub_rows.append(dict(set=name, subset=sub, n=sum(c.values()), **c, OR=np.exp(l),
                             lo=np.exp(l - 1.96 * np.sqrt(v)), hi=np.exp(l + 1.96 * np.sqrt(v)),
                             p_within=stats.fisher_exact([[c["MD"], c["JA"]], [c["JD"], c["MA"]]])[1]))
sub = pd.DataFrame(sub_rows)
sub.to_csv(os.path.join(args.out, "fisher_2x2_subsets.tsv"), sep="\t", index=False)
print(sub.round(3).to_string(index=False))
