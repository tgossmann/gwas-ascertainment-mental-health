#!/usr/bin/env python3
"""Effect-direction check of the well-being summary statistics (Baselmans et al. 2019).

For each well-being file, the major-depression and schizophrenia lead SNPs
(ss_sets/ss_trait_leads.tsv) are looked up, and the share whose risk allele has a
positive coefficient in the file as coded (A1 = effect allele) is reported, for
all shared SNPs and for those with p < 1e-3 in the well-being file. Run on the
machine holding the summary statistics (files are large):

    python3 20_direction_check.py LS   (PA, NEU, DEPS)
"""
import sys
import numpy as np
import pandas as pd

t = sys.argv[1]
L = pd.read_csv("ss_sets/ss_trait_leads.tsv", sep="\t")
ref = L[L.trait.isin(["MDD", "SCZ"])][["trait", "rsid", "risk", "nonrisk", "p"]]
ids = set(ref.rsid)
out = []
for ch in pd.read_csv(f"sumstats/{t}_Baselmans2019.h.tsv.gz", sep=" ", usecols=["RS", "A1", "A2", "BETA", "P"],
                      chunksize=2_000_000):
    out.append(ch[ch.RS.isin(ids)])
d = pd.concat(out).merge(ref, left_on="RS", right_on="rsid")
d = d[((d.A1 == d.risk) & (d.A2 == d.nonrisk)) | ((d.A1 == d.nonrisk) & (d.A2 == d.risk))]
d["up"] = np.where(d.A1 == d.risk, d.BETA > 0, d.BETA < 0)
for tr, x in d.groupby("trait"):
    for lab, y in (("all", x), ("p<1e-3", x[x.P < 1e-3])):
        print(t, tr, lab, len(y), round(y.up.mean(), 3), sep="\t")
