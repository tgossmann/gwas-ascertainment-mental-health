#!/usr/bin/env python3
"""CpG check: allele state of risk alleles at CpG and non-CpG lead SNPs.

A lead SNP is CpG-related if either of its two alleles forms a CpG
dinucleotide with the flanking reference bases (forward strand): allele C
followed by G, or allele G preceded by C. CpG sites mutate about ten times
faster than other sites and their ancestral allele is inferred less
reliably. For each set and population we report the share of CpG SNPs,
f_minor and f_derived, and the 2x2 odds ratio (see 09_fisher_2x2.py) for
non-CpG and CpG SNPs separately.

Usage : python3 12_cpg.py --sets ../g_sets_flip --annotation ../annotation_allpops.tsv \
            --flanks ../flanks.tsv --out ../g_results_flip [--pop eur]
Output: <out>/cpg.tsv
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
ap.add_argument("--flanks", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--pop", default="eur")
args = ap.parse_args()

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
src = open(os.path.join(here, "08_trait_vs_diseases.py")).read()
src = src[:src.index("trt = resolve(")]
ns = {"__file__": os.path.join(here, "08_trait_vs_diseases.py")}
argv = sys.argv
sys.argv = [argv[0], "--sets", args.sets, "--annotation", args.annotation, "--out", args.out, "--pop", args.pop]
exec(compile(src, "08_trait_vs_diseases.py", "exec"), ns)
resolve, rd = ns["resolve"], ns["rd"]

fl = pd.read_csv(args.flanks, sep="\t", dtype=str).drop_duplicates("rsid")
fl = fl[fl["context"].str.len() == 3]


def annotate(d):
    d = d.merge(fl[["rsid", "context"]], on="rsid", how="inner")
    left, mid, right = d["context"].str[0], d["context"].str[1], d["context"].str[2]
    ok = (mid == d["ref"]) | (mid == d["alt"])          # flank refers to this SNP
    d = d[ok].copy()
    left, right = left[ok], right[ok]

    def cpg(a):
        return ((a == "C") & (right == "G")) | ((a == "G") & (left == "C"))
    d["cpg"] = cpg(d["ref"]) | cpg(d["alt"])
    return d


def odds(d):
    c = d["cls"].value_counts()
    a, b, cc, e = (c.get("MD", 0) + .5, c.get("JA", 0) + .5, c.get("JD", 0) + .5, c.get("MA", 0) + .5)
    l, se = np.log(a * e / (b * cc)), np.sqrt(1 / a + 1 / b + 1 / cc + 1 / e)
    return np.exp(l), np.exp(l - 1.96 * se), np.exp(l + 1.96 * se), l, se ** 2


grp = annotate(resolve(rd("group_snps.tsv")))
ref = annotate(resolve(rd("reference_snps.tsv")))
minor = lambda d: (d["liab_freq"] < 0.5).mean()
rows = []
for name, d in [(g, grp[grp["group"] == g]) for g in ["wellbeing_spectrum", "internalizing", "sb"]] + \
               [("other diseases", ref)]:
    r = dict(set=name, n=len(d), share_cpg=d["cpg"].mean())
    for lab, x in (("noncpg", d[~d["cpg"]]), ("cpg", d[d["cpg"]])):
        o, lo, hi, l, v = odds(x)
        r.update({f"n_{lab}": len(x), f"f_minor_{lab}": minor(x), f"f_derived_{lab}": x["der"].mean(),
                  f"OR_{lab}": o, f"lo_{lab}": lo, f"hi_{lab}": hi, f"l_{lab}": l, f"v_{lab}": v})
    r["p_cpg_vs_noncpg"] = 2 * stats.norm.sf(abs(r["l_cpg"] - r["l_noncpg"]) / np.sqrt(r["v_cpg"] + r["v_noncpg"]))
    rows.append(r)
res = pd.DataFrame(rows).drop(columns=[c for c in pd.DataFrame(rows).columns if c[:2] in ("l_", "v_")])
# share of CpG SNPs: groups vs other diseases (Fisher)
for i, r in res.iterrows():
    if r["set"] != "other diseases":
        a = int(round(r["share_cpg"] * r["n"]))
        b = int(round(res.iloc[-1]["share_cpg"] * res.iloc[-1]["n"]))
        res.loc[i, "p_share_vs_other"] = stats.fisher_exact([[a, r["n"] - a], [b, res.iloc[-1]["n"] - b]])[1]
res.to_csv(os.path.join(args.out, "cpg.tsv"), sep="\t", index=False)
pd.set_option("display.width", 220)
print(f"flanks matched: groups {len(grp)}, reference {len(ref)}")
print(res.round(3).to_string(index=False))
