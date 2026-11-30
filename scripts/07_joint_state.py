#!/usr/bin/env python3
"""Joint allele state of risk alleles: minor/major x derived/ancestral.

Each lead SNP falls into one of four classes:
  MD  risk allele minor and derived      (DAF < 0.5, risk = derived)
  MA  risk allele minor and ancestral    (DAF > 0.5, risk = ancestral)
  JD  risk allele major and derived      (DAF > 0.5, risk = derived)
  JA  risk allele major and ancestral    (DAF < 0.5, risk = ancestral)
Minor and derived status are correlated because most derived alleles are
below 0.5, so the informative quantity is the share of derived risk alleles
*within* each stratum of derived allele frequency:
  low  stratum (DAF < 0.5): P(risk derived) = MD / (MD + JA)
  high stratum (DAF > 0.5): P(risk derived) = JD / (JD + MA)
Neutral expectation: 0.5 in both strata (GWAS power does not depend on which
allele carries the effect). Null: 1,000 reference-disease sets matched to the
focal set in size and DAF (20 bins of 0.05).

Usage : python3 07_joint_state.py --sets ../g_sets_flip --annotation ../annotation.tsv \
            --out ../g_results_flip [--pop eur]
Output: <out>/joint_state.tsv, <out>/joint_state_tests.tsv
"""
import argparse
import os
import numpy as np
import pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--sets", required=True)
ap.add_argument("--annotation", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--pop", default="eur")
ap.add_argument("--ndraws", type=int, default=1000)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
rng = np.random.default_rng(args.seed)
AF = f"af_{args.pop}_alt"
COMP = str.maketrans("ACGT", "TGCA")
GROUPS = ["wellbeing_spectrum", "internalizing", "sb", "neurodevelopmental"]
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


grp = resolve(rd("group_snps.tsv"))
ref = resolve(rd("reference_snps.tsv"))


def stats_of(d):
    c = d["cls"].value_counts().reindex(["MD", "MA", "JD", "JA"], fill_value=0)
    lo, hi = d[~d["high"]], d[d["high"]]
    return dict(n=len(d), **{f"n_{k}": int(v) for k, v in c.items()},
                **{f"share_{k}": v / len(d) for k, v in c.items()},
                n_low=len(lo), p_der_low=lo["der"].mean() if len(lo) else np.nan,
                n_high=len(hi), p_der_high=hi["der"].mean() if len(hi) else np.nan)


def null_of(d):
    need = np.bincount(d["daf_bin"], minlength=20)
    pool_bin = ref["daf_bin"].to_numpy()
    idx = [np.flatnonzero(pool_bin == b) for b in range(20)]
    der, high = ref["der"].to_numpy(), ref["high"].to_numpy()
    out = np.full((args.ndraws, 2), np.nan)
    for i in range(args.ndraws):
        sel = np.concatenate([rng.choice(idx[b], need[b], replace=len(idx[b]) < need[b])
                              for b in range(20) if need[b] > 0 and len(idx[b]) > 0])
        out[i] = der[sel][~high[sel]].mean(), der[sel][high[sel]].mean()
    return out


def emp_p(x, null):
    null = null[~np.isnan(null)]
    return min(1.0, 2 * min(((null <= x).sum() + 1) / (len(null) + 1),
                            ((null >= x).sum() + 1) / (len(null) + 1)))


rows = []
for g in GROUPS:
    d = grp[grp["group"] == g]
    if len(d) < 30:
        continue
    s = stats_of(d)
    nl = null_of(d)
    s.update(set=g, null_p_der_low=np.nanmean(nl[:, 0]), null_p_der_high=np.nanmean(nl[:, 1]),
             p_low_vs_null=emp_p(s["p_der_low"], nl[:, 0]),
             p_high_vs_null=emp_p(s["p_der_high"], nl[:, 1]),
             binom_low=stats.binomtest(int(d[~d["high"]]["der"].sum()), s["n_low"]).pvalue,
             binom_high=stats.binomtest(int(d[d["high"]]["der"].sum()), s["n_high"]).pvalue
             if s["n_high"] else np.nan)
    rows.append(s)
s = stats_of(ref)
s.update(set="reference_disease",
         binom_low=stats.binomtest(int(ref[~ref["high"]]["der"].sum()), s["n_low"]).pvalue,
         binom_high=stats.binomtest(int(ref[ref["high"]]["der"].sum()), s["n_high"]).pvalue)
rows.append(s)
res = pd.DataFrame(rows)
cols = ["set"] + [c for c in res.columns if c != "set"]
res[cols].to_csv(os.path.join(args.out, "joint_state.tsv"), sep="\t", index=False)

# well-being spectrum vs each disorder group: 4-class distribution (chi2, 3 df)
# and derived share within each DAF stratum (Fisher)
tests = []
wb = grp[grp["group"] == "wellbeing_spectrum"]
for g in GROUPS[1:] + ["reference_disease"]:
    o = ref if g == "reference_disease" else grp[grp["group"] == g]
    tab = pd.crosstab(pd.concat([wb, o])["cls"], np.r_[np.zeros(len(wb)), np.ones(len(o))])
    chi2, p, dof, _ = stats.chi2_contingency(tab)
    t = dict(comparison=f"wellbeing_spectrum vs {g}", chi2_4class=chi2, df=dof, p_4class=p)
    for name, mask_wb, mask_o in (("low", ~wb["high"], ~o["high"]), ("high", wb["high"], o["high"])):
        a, b = wb[mask_wb]["der"], o[mask_o]["der"]
        t[f"fisher_{name}"] = stats.fisher_exact([[a.sum(), len(a) - a.sum()],
                                                   [b.sum(), len(b) - b.sum()]])[1]
    tests.append(t)
pd.DataFrame(tests).to_csv(os.path.join(args.out, "joint_state_tests.tsv"), sep="\t", index=False)

pd.set_option("display.width", 200)
show = res[["set", "n", "share_MD", "share_MA", "share_JD", "share_JA", "n_low", "p_der_low",
            "null_p_der_low", "p_low_vs_null", "n_high", "p_der_high", "null_p_der_high",
            "p_high_vs_null", "binom_low", "binom_high"]]
print(show.round(3).to_string(index=False))
print(pd.DataFrame(tests).round(3).to_string(index=False))
