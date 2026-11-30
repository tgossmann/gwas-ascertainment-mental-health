#!/usr/bin/env python3
"""Population-genetic tests of risk alleles across the mental health spectrum.

Trait groups follow published classifications (config/traits.tsv):
  wellbeing_spectrum   life satisfaction, positive affect, subjective well-being,
                       neuroticism, depressive symptoms (Baselmans et al. 2019)
  internalizing        MDD, anxiety disorders, PTSD        (Grotzinger et al.)
  sb                   schizophrenia, bipolar disorder     (Grotzinger et al.)
  neurodevelopmental   ASD, ADHD                           (Grotzinger et al.)
  compulsive           anorexia nervosa, OCD               (Grotzinger et al.)

Risk allele = allele that increases disorder risk, neuroticism or depressive
symptoms, or decreases well-being (see 01_build_sets.py).

Statistics for a set of risk alleles:
  f_minor    share of risk alleles that are the minor allele (1000 Genomes)
  f_derived  share of risk alleles that are derived (Ensembl ancestral allele)
Expected without any link between direction of effect and allele state: 0.5.
Each set is also compared with 1,000 random sets of other GWAS Catalog disease
lead SNPs matched in size and MAF distribution.

Outputs (in --out):
  group_summary.tsv, trait_summary.tsv   per set, vs 0.5 and vs matched null
  group_tests.tsv      MAF-adjusted logistic likelihood-ratio tests:
                       well-being spectrum vs internalizing; heterogeneity among
                       traits within the well-being spectrum and within the
                       internalizing factor; heterogeneity across groups; each
                       group vs the well-being spectrum; all lead SNPs and
                       excluding loci shared between groups
  shared_loci.tsv      SNPs associated in >1 group: same risk allele?
  daf_tests.tsv        pairwise DAF/MAF distribution comparisons
  profile_coarse.tsv   shares in 3 MAF / 3 DAF bins with Wilson intervals
  reference_traits_summary.tsv   statistics for every reference disease trait
  fecundity_exploratory.tsv      descriptive only

Usage : python3 03_analyse.py --sets ../sets --annotation ../annotation.tsv --out ../results
"""
import argparse
import itertools
import os
import numpy as np
import pandas as pd
from scipy import stats
from common import bootstrap_share

ap = argparse.ArgumentParser()
ap.add_argument("--sets", required=True)
ap.add_argument("--annotation", default=None, help="default: <sets>/annotation.tsv")
ap.add_argument("--out", required=True)
ap.add_argument("--ndraws", type=int, default=1000)
ap.add_argument("--window", type=int, default=500_000)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--pop", choices=["eur", "afr", "eas", "sas", "amr"], default="eur",
                help="1000 Genomes population used for minor / derived allele frequencies")
ap.add_argument("--min-test-n", type=int, default=30,
                help="groups/traits with fewer lead SNPs are reported but not tested")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
rng = np.random.default_rng(args.seed)
GROUPS = ["wellbeing_spectrum", "internalizing", "sb", "neurodevelopmental", "compulsive"]
MAF_BINS = np.linspace(0, 0.5, 11)
COMP = str.maketrans("ACGT", "TGCA")
AF = f"af_{args.pop}_alt"


def read(name):
    return pd.read_csv(os.path.join(args.sets, name), sep="\t", dtype={"rsid": str, "chr": str})


ann = pd.read_csv(args.annotation or os.path.join(args.sets, "annotation.tsv"), sep="\t",
                  dtype={"rsid": str, "ref": str, "alt": str, "ancestral": str})
ann = ann.drop_duplicates("rsid")


def resolve(df):
    """Attach annotation; resolve risk allele, its frequency and its state."""
    d = df.merge(ann, on="rsid", how="left")
    n0 = len(d)
    d = d[d["ref"].notna() & d["alt"].notna() & d[AF].notna()].copy()
    d["af_alt"] = d[AF].astype(float)
    pal = (d["ref"] + d["alt"]).isin(["AT", "TA", "CG", "GC"])
    rep = d["allele"].astype(str).copy()
    off = (rep != d["ref"]) & (rep != d["alt"]) & ~pal
    rep[off] = rep[off].str.translate(COMP)          # opposite-strand report
    ok = (rep == d["ref"]) | (rep == d["alt"])
    d, rep = d[ok].copy(), rep[ok]
    other = np.where(rep == d["ref"], d["alt"], d["ref"])
    d["liab"] = np.where(d["liab_is_reported"].astype(str) == "True", rep, other)
    d["liab_freq"] = np.where(d["liab"] == d["alt"], d["af_alt"], 1 - d["af_alt"])
    d = d[(d["liab_freq"] > 0) & (d["liab_freq"] < 1)].copy()
    d["maf"] = np.minimum(d["liab_freq"], 1 - d["liab_freq"])
    d["liab_minor"] = np.where(d["liab_freq"] == 0.5, np.nan, (d["liab_freq"] < 0.5).astype(float))
    anc_ok = d["ancestral"].isin(list("ACGT")) & ((d["ancestral"] == d["ref"]) | (d["ancestral"] == d["alt"]))
    d["liab_derived"] = np.where(anc_ok, (d["liab"] != d["ancestral"]).astype(float), np.nan)
    d["daf"] = np.where(anc_ok, np.where(d["ancestral"] == d["alt"], 1 - d["af_alt"], d["af_alt"]), np.nan)
    d["maf_bin"] = np.digitize(d["maf"], MAF_BINS[1:-1])
    return d, n0


harm, _ = resolve(read("harmonised_all.tsv"))
trt, n_t = resolve(read("trait_snps.tsv"))
grp, n_g = resolve(read("group_snps.tsv"))
ref, n_r = resolve(read("reference_snps.tsv"))
print(f"annotated: traits {len(trt)}/{n_t}, groups {len(grp)}/{n_g}, reference {len(ref)}/{n_r}")


# ---------------------------------------------------------------- helpers
def summarise(d):
    m, lo, hi = bootstrap_share(d["liab_minor"])
    dm, dlo, dhi = bootstrap_share(d["liab_derived"])
    return {"n": len(d), "f_minor": m, "f_minor_lo": lo, "f_minor_hi": hi,
            "f_derived": dm, "f_derived_lo": dlo, "f_derived_hi": dhi,
            "mean_maf": d["maf"].mean(), "mean_daf": d["daf"].mean()}


def matched_null(d, pool):
    need = np.bincount(d["maf_bin"], minlength=len(MAF_BINS) - 1)
    idx = [np.flatnonzero(pool["maf_bin"].to_numpy() == b) for b in range(len(need))]
    lm, ld = pool["liab_minor"].to_numpy(), pool["liab_derived"].to_numpy()
    out = np.full((args.ndraws, 2), np.nan)
    for i in range(args.ndraws):
        sel = [rng.choice(idx[b], need[b], replace=len(idx[b]) < need[b])
               for b in range(len(need)) if need[b] > 0 and len(idx[b]) > 0]
        if sel:
            sel = np.concatenate(sel)
            out[i] = np.nanmean(lm[sel]), np.nanmean(ld[sel])
    return out


def emp_p(x, null):
    null = null[~np.isnan(null)]
    if len(null) == 0 or np.isnan(x):
        return np.nan
    return min(1.0, 2 * min(((null <= x).sum() + 1) / (len(null) + 1),
                            ((null >= x).sum() + 1) / (len(null) + 1)))


def logit_fit(y, X):
    beta = np.zeros(X.shape[1])
    for _ in range(50):
        eta = np.clip(X @ beta, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        W = p * (1 - p) + 1e-10
        step = np.linalg.lstsq(X.T @ (X * W[:, None]), X.T @ (y - p), rcond=None)[0]
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    p = np.clip(1 / (1 + np.exp(-(X @ beta))), 1e-12, 1 - 1e-12)
    return beta, float((y * np.log(p) + (1 - y) * np.log(1 - p)).sum())


def lrt(d, outcome, label_col):
    """LR test for differences between the categories of `label_col`,
    adjusted for MAF bin. Returns chi2, df, p, and per-category shares."""
    d = d[d[outcome].notna()]
    k = d[label_col].nunique()
    if k < 2:
        return np.nan, np.nan, np.nan
    y = d[outcome].to_numpy()
    X0 = np.c_[np.ones(len(d)), pd.get_dummies(d["maf_bin"].astype(str), drop_first=True, dtype=float).to_numpy()]
    X1 = np.c_[X0, pd.get_dummies(d[label_col], drop_first=True, dtype=float).to_numpy()]
    _, ll0 = logit_fit(y, X0)
    _, ll1 = logit_fit(y, X1)
    stat = 2 * (ll1 - ll0)
    return stat, k - 1, stats.chi2.sf(stat, k - 1)


# ------------------------------------------------- shared loci between groups
rows = []
for a, b in itertools.combinations(GROUPS, 2):
    la = harm[harm["group"] == a].groupby("rsid")["liab"].agg(lambda s: s.mode().iloc[0])
    lb = harm[harm["group"] == b].groupby("rsid")["liab"].agg(lambda s: s.mode().iloc[0])
    common = la.index.intersection(lb.index)
    if len(common):
        same = int((la[common] == lb[common]).sum())
        rows.append({"group_a": a, "group_b": b, "n_shared_snps": len(common),
                     "share_same_risk_allele": same / len(common),
                     "binom_p_vs_0.5": stats.binomtest(same, len(common)).pvalue})
pd.DataFrame(rows).to_csv(os.path.join(args.out, "shared_loci.tsv"), sep="\t", index=False)

by_chr = {c: g for c, g in harm.groupby("chr")}


def flag_shared(d):
    """Lead SNP is 'shared' if an association from another group lies within
    the pruning window."""
    flags = []
    for r in d.itertuples():
        g = by_chr.get(r.chr)
        flags.append(bool(g is not None and ((g["group"] != r.group) &
                                            ((g["pos"] - r.pos).abs() <= args.window)).any()))
    return d.assign(shared_locus=flags)


grp = flag_shared(grp)
trt = flag_shared(trt)


# ------------------------------------------------- per-set summaries
def table(sets):
    out = []
    for name, d in sets:
        s = summarise(d)
        s.update({"set": name, "group": d["group"].iloc[0],
                  "fecundity_ratio": d["fecundity_ratio"].iloc[0],
                  "share_shared_locus": d["shared_locus"].mean()})
        nul = matched_null(d, ref)
        s["null_f_minor"], s["null_f_derived"] = np.nanmean(nul, axis=0)
        s["null_f_minor_lo"], s["null_f_derived_lo"] = np.nanquantile(nul, 0.025, axis=0)
        s["null_f_minor_hi"], s["null_f_derived_hi"] = np.nanquantile(nul, 0.975, axis=0)
        s["p_minor_vs_matched"] = emp_p(s["f_minor"], nul[:, 0])
        s["p_derived_vs_matched"] = emp_p(s["f_derived"], nul[:, 1])
        for k in ("minor", "derived"):
            x = d[f"liab_{k}"].dropna()
            s[f"binom_p_{k}_vs_half"] = stats.binomtest(int(x.sum()), len(x)).pvalue if len(x) else np.nan
        out.append(s)
    return pd.DataFrame(out)


refsum = pd.DataFrame([dict(trait=t, **summarise(d)) for t, d in ref.groupby("trait")])
grp_tab = table([(g, grp[grp["group"] == g]) for g in GROUPS if (grp["group"] == g).any()])
trait_tab = table([(t, d) for t, d in trt.groupby("trait")])
for tab in (grp_tab, trait_tab):
    for k in ("f_minor", "f_derived"):
        tab[f"{k}_pct_among_ref_traits"] = [(refsum[k] <= v).mean() for v in tab[k]]
grp_tab.to_csv(os.path.join(args.out, "group_summary.tsv"), sep="\t", index=False)
trait_tab.to_csv(os.path.join(args.out, "trait_summary.tsv"), sep="\t", index=False)
refsum.to_csv(os.path.join(args.out, "reference_traits_summary.tsv"), sep="\t", index=False)

# ------------------------------------------------- tests
testable = [g for g in GROUPS if (grp["group"] == g).sum() >= args.min_test_n]
tests = []
for subset, d0 in (("all lead SNPs", grp), ("excluding shared loci", grp[~grp["shared_locus"]])):
    for outcome in ("liab_minor", "liab_derived"):
        def add(test, d, col):
            chi2, df, p = lrt(d, outcome, col)
            tests.append({"subset": subset, "outcome": outcome, "test": test,
                          "n": int(d[outcome].notna().sum()), "chi2": chi2, "df": df, "p": p})
        for g in testable:
            if g != "wellbeing_spectrum":
                add(f"well-being spectrum vs {g}",
                    d0[d0["group"].isin(["wellbeing_spectrum", g])], "group")
        add("heterogeneity across groups", d0[d0["group"].isin(testable)], "group")
        for g in ("wellbeing_spectrum", "internalizing", "sb"):
            dd = d0[d0["group"] == g]
            keep_traits = dd["trait"].value_counts()
            keep_traits = keep_traits[keep_traits >= 20].index
            add(f"heterogeneity among traits within {g}", dd[dd["trait"].isin(keep_traits)], "trait")
pd.DataFrame(tests).to_csv(os.path.join(args.out, "group_tests.tsv"), sep="\t", index=False)

# ------------------------------------------------- frequency-spectrum comparisons
sets_all = {g: grp[grp["group"] == g] for g in GROUPS if (grp["group"] == g).any()}
sets_all["reference_disease"] = ref
dt = []
for a, b in itertools.combinations(sets_all, 2):
    for col in ("daf", "maf"):
        x, y = sets_all[a][col].dropna(), sets_all[b][col].dropna()
        if len(x) > 4 and len(y) > 4:
            dt.append({"a": a, "b": b, "stat": col, "mean_a": x.mean(), "mean_b": y.mean(),
                       "ks_p": stats.ks_2samp(x, y).pvalue,
                       "mannwhitney_p": stats.mannwhitneyu(x, y).pvalue})
pd.DataFrame(dt).to_csv(os.path.join(args.out, "daf_tests.tsv"), sep="\t", index=False)


# ------------------------------------------------- coarse profiles with Wilson CIs
def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    ph = k / n
    c = (ph + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


rows_c = []
for name, col, stat, bins in (("maf", "maf", "liab_minor", [0, 0.1, 0.3, 0.5]),
                              ("daf", "daf", "liab_derived", [0, 1 / 3, 2 / 3, 1])):
    for label, d in sets_all.items():
        b = pd.cut(d[col], bins, include_lowest=True)
        for iv, g in d.groupby(b, observed=False):
            x = g[stat].dropna()
            lo, hi = wilson(x.sum(), len(x))
            rows_c.append({"by": name, "set": label, "bin": str(iv), "bin_mid": iv.mid,
                           "n": len(x), "share": x.mean() if len(x) else np.nan, "lo": lo, "hi": hi})
pd.DataFrame(rows_c).to_csv(os.path.join(args.out, "profile_coarse.tsv"), sep="\t", index=False)

# ------------------------------------------------- fecundity (descriptive only)
trait_tab[trait_tab["fecundity_ratio"].notna()][["set", "group", "n", "fecundity_ratio", "f_minor",
                                                 "f_derived"]].to_csv(
    os.path.join(args.out, "fecundity_exploratory.tsv"), sep="\t", index=False)
grp.to_csv(os.path.join(args.out, "group_snps_annotated.tsv"), sep="\t", index=False)
trt.to_csv(os.path.join(args.out, "trait_snps_annotated.tsv"), sep="\t", index=False)

pd.set_option("display.width", 220)
cols = ["set", "n", "f_minor", "null_f_minor", "p_minor_vs_matched", "f_derived", "null_f_derived",
        "p_derived_vs_matched", "share_shared_locus"]
print("\nGROUPS\n", grp_tab[cols].round(3).to_string(index=False))
print("\nTRAITS\n", trait_tab[cols + ["group"]].round(3).to_string(index=False))
print("\nTESTS\n", pd.DataFrame(tests).round(4).to_string(index=False))
print("\nSHARED LOCI\n", pd.DataFrame(rows).round(3).to_string(index=False))
