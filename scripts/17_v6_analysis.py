#!/usr/bin/env python3
"""All results of manuscript v6 (summary-statistics analysis).

Main statistic: f_minor, the share of lead SNPs whose risk allele is the minor
allele (expected 0.5 without selection; needs no ancestral allele). Secondary:
the odds ratio of the joint allele state (derived allele minor/major x risk
allele derived/ancestral; 09_fisher_2x2.py).

Comparisons use a block bootstrap over 5-Mb genomic blocks (2,000 replicates),
resampling all SNP sets jointly, so that loci shared between groups and
residual linkage disequilibrium are accounted for. The reference (other
diseases) is the mean of the per-disease values (each disease weighted
equally). Primary test (stated before the threshold and CpG analyses): pooled
psychiatric loci vs other diseases at p < 1e-5 in each of the five 1000
Genomes populations, Holm-corrected over the five populations.

Also: three GWAS thresholds (1e-5, 1e-6, 5e-8), effect-size adjustment
(logistic regression, case-control traits), CpG split, raw 2x2 counts, a GWAS
metadata table and a simulation of both statistics under a neutral model,
selection and ancestral-allele misassignment.

Usage : python3 17_v6_analysis.py --base .. --out ../results_tex --fig ../figures
Output: v6_numbers.tex (+ placeholder), table_v6_*.tex, v6_*.tsv, Fig*_v6_*.pdf/png
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="..")
ap.add_argument("--out", default="../results_tex")
ap.add_argument("--fig", default="../figures")
ap.add_argument("--boot", type=int, default=10000)
ap.add_argument("--block", type=float, default=5e6)
args = ap.parse_args()
B = args.base
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
from common import prune_by_distance  # noqa: E402

SRC = open(os.path.join(here, "08_trait_vs_diseases.py")).read()
SRC = SRC[:SRC.index("trt = resolve(")]
POPS = [("eur", "Eur", "European"), ("afr", "Afr", "African"), ("eas", "Eas", "East Asian"),
        ("sas", "Sas", "South Asian"), ("amr", "Amr", "American")]
GROUPS = [("wellbeing_spectrum", "WB", "Well-being spectrum"), ("internalizing", "INT", "Internalizing"),
          ("sb", "SB", "Schizophrenia--bipolar"), ("neurodevelopmental", "ND", "Neurodevelopmental"),
          ("compulsive", "COMP", "Compulsive")]
MAIN3 = ["wellbeing_spectrum", "internalizing", "sb"]
CC = ["internalizing", "sb", "neurodevelopmental", "compulsive"]       # case-control psychiatric groups
THR = [(1e-5, "A", "$10^{-5}$"), (1e-6, "B", "$10^{-6}$"), (5e-8, "C", "$5\\times10^{-8}$")]
rng = np.random.default_rng(1)
fl = pd.read_csv(os.path.join(B, "flanks_all.tsv"), sep="\t", dtype=str).drop_duplicates("rsid")
leads = pd.read_csv(os.path.join(B, "ss_sets", "ss_trait_leads.tsv"), sep="\t")
DIG = dict(zip("0123456789", ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]))
macros = {}


def m(k, v):
    macros["V" + "".join(DIG.get(ch, ch) for ch in k)] = v


def pv(p):
    if pd.isna(p):
        return "--"
    if p < 0.001:
        return "<0.001"
    return f"{p:.2f}" if p >= 0.1 else f"{p:.3g}"


def pc(x):
    return f"{100 * x:.1f}"


def load(pop):
    sys.argv = ["x", "--sets", os.path.join(B, "g_sets_ss"), "--annotation",
                os.path.join(B, "annotation_ss_all.tsv"), "--out", "/tmp", "--pop", pop]
    ns = {"__file__": os.path.join(here, "08_trait_vs_diseases.py")}
    exec(compile(SRC, "08", "exec"), ns)
    out = []
    for f in ("group_snps.tsv", "reference_snps.tsv"):
        d = ns["resolve"](ns["rd"](f))
        d = d.merge(fl[["rsid", "context"]], on="rsid", how="left")
        L, M, R = d["context"].str[0], d["context"].str[1], d["context"].str[2]
        ok = d["context"].notna() & ((M == d["ref"]) | (M == d["alt"]))
        c = lambda a: ((a == "C") & (R == "G")) | ((a == "G") & (L == "C"))  # noqa: E731
        d["cpg"] = np.where(ok, (c(d["ref"]) | c(d["alt"])).astype(float), np.nan)
        d = d.merge(leads[["trait", "rsid", "abs_effect", "effect_scale"]], on=["trait", "rsid"], how="left")
        d["p"] = d["p"].astype(float)
        d["pos"] = d["pos"].astype(int)
        lf = d["liab_freq"]
        d["minor"] = np.where(lf.isna() | (lf <= 0) | (lf >= 1) | (lf == 0.5), np.nan, (lf < 0.5).astype(float))
        d["block"] = d["chr"].astype(str) + ":" + (d["pos"] // args.block).astype(int).astype(str)
        out.append(d)
    return out


def counts(d):
    c = d["cls"].value_counts()
    return {k: int(c.get(k, 0)) for k in ("MD", "MA", "JD", "JA")}


def odds(d):
    c = counts(d)
    a, b, cc, e = c["MD"] + .5, c["MA"] + .5, c["JD"] + .5, c["JA"] + .5
    l, se = np.log(a * b / (cc * e)), np.sqrt(1 / a + 1 / b + 1 / cc + 1 / e)
    return np.exp(l), np.exp(l - 1.96 * se), np.exp(l + 1.96 * se), l, se


class Boot:
    """Joint block bootstrap of several SNP sets."""

    def __init__(self, sets, seed=None):
        self.blocks = sorted(set().union(*[set(s["block"]) for s in sets.values()]))
        self.idx = {b: i for i, b in enumerate(self.blocks)}
        k = len(self.blocks)
        r = rng if seed is None else np.random.default_rng(seed)
        draws = r.integers(0, k, size=(args.boot, k))
        self.W = np.stack([np.bincount(r, minlength=k) for r in draws]).astype(float)
        self.sets = sets

    def arrays(self, d):
        bi = d["block"].map(self.idx).to_numpy()
        ok = ~np.isnan(d["minor"].to_numpy())
        n = np.bincount(bi[ok], minlength=len(self.blocks)).astype(float)
        mm = np.bincount(bi[ok], weights=d["minor"].to_numpy()[ok], minlength=len(self.blocks))
        return n, mm

    def fmin(self, name):
        d = self.sets[name]
        if "trait" in d and name == "ref":
            fs = []
            for _, x in d.groupby("trait"):
                n, mm = self.arrays(x)
                fs.append((self.W @ mm) / (self.W @ n))
            return np.mean(fs, axis=0)
        n, mm = self.arrays(d)
        return (self.W @ mm) / (self.W @ n)


def fmin_point(d, eq=False):
    if eq:
        return np.mean([x["minor"].mean() for _, x in d.groupby("trait")])
    return d["minor"].mean()


def bp(obs, dist):
    """Two-sided bootstrap p value for difference 0 (percentile method)."""
    dist = dist[~np.isnan(dist)]
    return min(1.0, 2 * min((dist <= 0).mean(), (dist >= 0).mean()) + 1 / len(dist))


def sets_at(grp, ref, thr):
    g = grp[grp["p"] < thr]
    pool = prune_by_distance(g[g["group"].isin(MAIN3)].copy())
    s = {k: g[g["group"] == gg] for gg, k, _ in GROUPS}
    s["POOL"] = pool
    s["ref"] = ref[ref["p"] < thr]
    return s


def SEED(pop, tk):
    """bootstrap seed per population and threshold, shared with 18_v7_analysis.py"""
    import zlib
    return zlib.crc32(f"{pop}{tk}".encode())


rows, store = [], {}
for pop, PK, plab in POPS:
    grp, ref = load(pop)
    store[pop] = (grp, ref)
    for thr, TK, _ in THR:
        if TK != "A" and pop not in ("eur", "afr"):
            continue
        S = sets_at(grp, ref, thr)
        bs = Boot(S, seed=SEED(pop, TK))
        fr = bs.fmin("ref")
        fr_obs = fmin_point(S["ref"], eq=True)
        rows.append(dict(pop=pop, thr=TK, set="ref", n=int(S["ref"]["minor"].notna().sum()), f=fr_obs,
                         lo=np.nanpercentile(fr, 2.5), hi=np.nanpercentile(fr, 97.5)))
        for k in ["WB", "INT", "SB", "ND", "COMP", "POOL"]:
            d = S[k]
            if len(d) < 10:
                continue
            fb = bs.fmin(k)
            f_obs = fmin_point(d)
            diff = fb - fr
            o = odds(d)
            rows.append(dict(pop=pop, thr=TK, set=k, n=int(d["minor"].notna().sum()), f=f_obs, lo=np.nanpercentile(fb, 2.5),
                             hi=np.nanpercentile(fb, 97.5), diff=f_obs - fr_obs,
                             diff_lo=np.nanpercentile(diff, 2.5), diff_hi=np.nanpercentile(diff, 97.5),
                             p=bp(f_obs - fr_obs, diff), OR=o[0], OR_lo=o[1], OR_hi=o[2]))
        # well-being spectrum vs internalizing (joint bootstrap handles shared loci)
        d1, d2 = bs.fmin("WB"), bs.fmin("INT")
        obs = fmin_point(S["WB"]) - fmin_point(S["INT"])
        rows.append(dict(pop=pop, thr=TK, set="WBvINT", n=len(S["WB"]) + len(S["INT"]), diff=obs,
                         diff_lo=np.nanpercentile(d1 - d2, 2.5), diff_hi=np.nanpercentile(d1 - d2, 97.5),
                         p=bp(obs, d1 - d2)))
        # reference odds ratio (equal weight of log OR)
        per = [odds(x) for _, x in S["ref"].groupby("trait")]
        lr = np.mean([p[3] for p in per])
        se = np.sqrt(np.sum([p[4] ** 2 for p in per])) / len(per)
        rows[[i for i, r in enumerate(rows) if r["pop"] == pop and r["thr"] == TK and r["set"] == "ref"][0]].update(
            OR=np.exp(lr), OR_lo=np.exp(lr - 1.96 * se), OR_hi=np.exp(lr + 1.96 * se))
        if TK == "A":
            # CpG split, pooled vs reference
            for lab, sel in (("NoCpG", 0.0), ("CpG", 1.0)):
                S2 = {"POOL": S["POOL"][S["POOL"]["cpg"] == sel], "ref": S["ref"][S["ref"]["cpg"] == sel]}
                b2 = Boot(S2)
                diff = b2.fmin("POOL") - b2.fmin("ref")
                obs = fmin_point(S2["POOL"]) - fmin_point(S2["ref"], eq=True)
                rows.append(dict(pop=pop, thr="A", set="POOL" + lab, n=int(S2["POOL"]["minor"].notna().sum()), f=fmin_point(S2["POOL"]),
                                 diff=obs, diff_lo=np.nanpercentile(diff, 2.5),
                                 diff_hi=np.nanpercentile(diff, 97.5), p=bp(obs, diff)))
                rows.append(dict(pop=pop, thr="A", set="ref" + lab, n=int(S2["ref"]["minor"].notna().sum()),
                                 f=fmin_point(S2["ref"], eq=True)))
    allx = pd.concat([grp, ref])
    m(f"NExcl{PK}", str(int(allx["minor"].isna().sum())))
    m(f"NHalf{PK}", str(int((allx["liab_freq"] == 0.5).sum())))
    print("done", pop)

res = pd.DataFrame(rows)
# Holm over the five populations for the primary test
prim = res[(res["set"] == "POOL") & (res["thr"] == "A")].copy()
order = prim["p"].sort_values().index
holm, run = {}, 0.0
for i, ix in enumerate(order):
    run = max(run, min(1.0, prim.loc[ix, "p"] * (len(order) - i)))
    holm[ix] = run
res.loc[list(holm), "p_holm"] = pd.Series(holm)
res.to_csv(os.path.join(args.out, "v6_results.tsv"), sep="\t", index=False)

# ---------------------------------------------------------------- macros from res
for r in res.itertuples():
    PK = dict((p, q) for p, q, _ in POPS)[r.pop]
    k = f"{r.set}{PK}{r.thr}"
    if not pd.isna(getattr(r, "f", np.nan)):
        m(f"F{k}", pc(r.f))
    if not pd.isna(getattr(r, "lo", np.nan)):
        m(f"F{k}CI", f"{pc(r.lo)}--{pc(r.hi)}")
    if not pd.isna(getattr(r, "diff", np.nan)):
        m(f"D{k}", f"{100 * r.diff:+.1f}".replace("-", "$-$"))
        m(f"D{k}CI", f"{100 * r.diff_lo:.1f} to {100 * r.diff_hi:.1f}".replace("-", "$-$"))
        m(f"P{k}", pv(r.p))
    if not pd.isna(getattr(r, "p_holm", np.nan)):
        m(f"PH{k}", pv(r.p_holm))
    if not pd.isna(getattr(r, "OR", np.nan)):
        m(f"OR{k}", f"{r.OR:.2f}")
        m(f"OR{k}CI", f"{r.OR_lo:.2f}--{r.OR_hi:.2f}")
    m(f"N{k}", f"{int(r.n):,}")
rA = res[(res["thr"] == "A")]
m("FrefRange", f"{pc(rA[rA['set'] == 'ref']['f'].min())}--{pc(rA[rA['set'] == 'ref']['f'].max())}")
m("ORrefRange", f"{rA[rA['set'] == 'ref']['OR'].min():.2f}--{rA[rA['set'] == 'ref']['OR'].max():.2f}")
m("NSigPoolNom", str(int((prim["p"] < 0.05).sum())))
m("NSigPoolHolm", str(int((res.loc[list(holm), "p_holm"] < 0.05).sum())))
wbi = rA[rA["set"] == "WBvINT"]
m("WBINTpMin", pv(wbi["p"].min()))
m("WBINTpMax", pv(wbi["p"].max()))
m("WBINThalfMax", f"{100 * max((wbi['diff_hi'] - wbi['diff_lo']).max() / 2, 0):.1f}")
m("WBINThalfMin", f"{100 * (wbi['diff_hi'] - wbi['diff_lo']).min() / 2:.1f}")
cp = rA[rA["set"].isin(["POOLNoCpG", "POOLCpG"])]
cr = rA[rA["set"].isin(["refNoCpG", "refCpG"])]
below = sum(r.f < cr[(cr["pop"] == r.pop) & (cr["set"] == "ref" + r.set[4:])]["f"].iloc[0] for r in cp.itertuples())
m("CpGBelow", str(int(below)))
m("CpGTests", str(len(cp)))

# ---------------------------------------------------------------- effect-size adjustment (case-control)
eff_rows = []
for pop, PK, plab in POPS[:2]:
    grp, ref = store[pop]
    g = grp[grp["group"].isin(CC) & (grp["effect_scale"] == "logOR")].assign(psych=1.0)
    r = ref[ref["effect_scale"] == "logOR"].assign(psych=0.0)
    d = pd.concat([g, r]).dropna(subset=["minor", "abs_effect"])
    d["ebin"] = pd.qcut(d["abs_effect"], 5, labels=False)
    y = d["minor"].to_numpy()
    X0 = sm.add_constant(d[["psych"]].to_numpy())
    f0 = sm.GLM(y, X0, family=sm.families.Binomial()).fit()
    E = pd.get_dummies(d["ebin"], prefix="e", drop_first=True).astype(float)
    X1 = sm.add_constant(np.column_stack([d["psych"].to_numpy(), E.to_numpy()]))
    f1 = sm.GLM(y, X1, family=sm.families.Binomial()).fit()
    for lab, f in (("Un", f0), ("Adj", f1)):
        b, se = f.params[1], f.bse[1]
        m(f"EM{lab}{PK}", f"{np.exp(b):.2f}")
        m(f"EM{lab}{PK}CI", f"{np.exp(b - 1.96 * se):.2f}--{np.exp(b + 1.96 * se):.2f}")
        m(f"EM{lab}P{PK}", pv(f.pvalues[1]))
        eff_rows.append(dict(pop=pop, model=lab, OR=np.exp(b), lo=np.exp(b - 1.96 * se), hi=np.exp(b + 1.96 * se),
                             p=f.pvalues[1]))

    edges = d.groupby("ebin")["abs_effect"].agg(["min", "max"])
    for b_, x in d.groupby("ebin"):
        for lab, s in (("psychiatric", x[x["psych"] == 1]), ("other", x[x["psych"] == 0])):
            k, n = int(s["minor"].sum()), len(s)
            lo, hi = stats.binomtest(k, n).proportion_ci(method="wilson") if n else (np.nan, np.nan)
            eff_rows.append(dict(pop=pop, model="bin", bin=int(b_) + 1, set=lab, n=n, f=k / n if n else np.nan,
                                 lo=lo, hi=hi, emin=edges.loc[b_, "min"], emax=edges.loc[b_, "max"]))
    m(f"EffNpsych{PK}", f"{int(d['psych'].sum()):,}")
    m(f"EffNother{PK}", f"{int((1 - d['psych']).sum()):,}")
eff = pd.DataFrame(eff_rows)
eff.to_csv(os.path.join(args.out, "v6_effect.tsv"), sep="\t", index=False)
cc_ = leads[leads["effect_scale"] == "logOR"]
m("EffPsychMed", f"{cc_[cc_['group'].isin(CC)]['abs_effect'].median():.3f}")
m("EffRefMed", f"{cc_[cc_['group'] == 'reference_disease']['abs_effect'].median():.3f}")
eb = eff[(eff["model"] == "bin")]
for pop, PK, _ in POPS[:2]:
    x = eb[(eb["pop"] == pop) & (eb["set"] == "psychiatric")].sort_values("bin")
    o = eb[(eb["pop"] == pop) & (eb["set"] == "other")].sort_values("bin")
    m(f"BinPsychLow{PK}", f"{int(x['n'].iloc[0]):,}")
    m(f"BinPsychHigh{PK}", f"{int(x['n'].iloc[-1]):,}")
    m(f"BinPsychAll{PK}", f"{int(x['n'].sum()):,}")
    m(f"BinPsychLowF{PK}", pc(x["f"].iloc[0]))
    m(f"BinPsychHighF{PK}", pc(x["f"].iloc[-1]))
    m(f"BinRefLow{PK}", pc(o["f"].iloc[0]))
    m(f"BinRefHigh{PK}", pc(o["f"].iloc[-1]))

# ---------------------------------------------------------------- simulation of both statistics
def simulate(n=400000, model="null", q=0.56, err=0.0, seed=7):
    r = np.random.default_rng(seed)
    x = np.arange(1, 200) / 200
    w = 1 / x
    daf = r.choice(x, n, p=w / w.sum())                      # neutral-like derived allele frequencies
    der_minor = daf < 0.5
    if model == "null":
        risk_der = r.random(n) < 0.5
    elif model == "minor":                                   # risk tied to the minor allele
        risk_minor = r.random(n) < q
        risk_der = np.where(der_minor, risk_minor, ~risk_minor)
    else:                                                    # risk tied to the derived allele
        risk_der = r.random(n) < q
    flip = r.random(n) < err                                 # misassigned ancestral allele
    der_minor_obs = np.where(flip, ~der_minor, der_minor)
    risk_der_obs = np.where(flip, ~risk_der, risk_der)
    risk_minor = np.where(der_minor_obs, risk_der_obs, ~risk_der_obs)
    MD = np.sum(der_minor_obs & risk_der_obs)
    JA = np.sum(der_minor_obs & ~risk_der_obs)
    JD = np.sum(~der_minor_obs & risk_der_obs)
    MA = np.sum(~der_minor_obs & ~risk_der_obs)
    return risk_minor.mean(), (MD * MA) / (JD * JA)


sim = []
for model, lab in (("null", "No selection"), ("minor", "Risk allele tends to be minor ($q=0.56$)"),
                   ("derived", "Risk allele tends to be derived ($q=0.56$)")):
    for err in (0.0, 0.05, 0.2):
        f, o = simulate(model=model, err=err)
        sim.append(dict(model=lab, err=err, f=f, OR=o))
sim = pd.DataFrame(sim)
with open(os.path.join(args.out, "table_v6_sim.tex"), "w") as fh:
    last = None
    for r in sim.itertuples():
        fh.write(f"{r.model if r.model != last else ''} & {100 * r.err:.0f}\\% & {pc(r.f)} & {r.OR:.2f} \\\\\n")
        last = r.model

# ---------------------------------------------------------------- tables
NAMES = {"ref": "Other diseases$^a$", "WB": "Well-being spectrum", "INT": "Internalizing",
         "SB": "Schizophrenia--bipolar", "ND": "Neurodevelopmental", "COMP": "Compulsive",
         "POOL": "Pooled$^b$"}
lines = []
for k in ["ref", "WB", "INT", "SB", "ND", "COMP", "POOL"]:
    x = rA[rA["set"] == k].set_index("pop")
    cells = [f"{pc(x.loc[p, 'f'])} ({pc(x.loc[p, 'lo'])}--{pc(x.loc[p, 'hi'])})" for p, _, _ in POPS]
    lines.append(f"{NAMES[k]} & {int(x.loc['eur', 'n']):,} & " + " & ".join(cells) + r" \\")
    if k != "ref":
        ps = []
        for p, _, _ in POPS:
            s = f"$p={pv(x.loc[p, 'p'])}$"
            if k == "POOL":
                s += f", Holm {pv(x.loc[p, 'p_holm'])}"
            ps.append(f"{{\\scriptsize {s}}}")
        lines.append(" & & " + " & ".join(ps) + r" \\[2pt]")
with open(os.path.join(args.out, "table_v6_groups.tex"), "w") as fh:
    fh.write("\n".join(lines) + "\n")

lines = []
for k in ["ref", "WB", "INT", "SB", "POOL"]:
    cells = []
    for pop in ("eur", "afr"):
        for _, TK, _ in THR:
            x = res[(res["set"] == k) & (res["pop"] == pop) & (res["thr"] == TK)]
            if not len(x):
                cells.append("--")
                continue
            x = x.iloc[0]
            s = f"{pc(x.f)} ({int(x.n)})\\newline{{\\scriptsize {pc(x.lo)}--{pc(x.hi)}}}"
            if k != "ref":
                s += f"\\newline{{\\scriptsize $p={pv(x.p)}$}}"
            cells.append(s)
    lines.append(f"{NAMES[k]} & " + " & ".join(cells) + r" \\[2pt]")
with open(os.path.join(args.out, "table_v6_thresholds.tex"), "w") as fh:
    fh.write("\n".join(lines) + "\n")

lines = []
for pop, _, plab in POPS:
    cells = []
    for sub in ("NoCpG", "CpG"):
        x = rA[(rA["set"] == "POOL" + sub) & (rA["pop"] == pop)].iloc[0]
        y_ = rA[(rA["set"] == "ref" + sub) & (rA["pop"] == pop)].iloc[0]
        cells += [f"{pc(x.f)} ({int(x.n)})", f"{pc(y_.f)} ({int(y_.n)})", pv(x.p)]
    lines.append(f"{plab} & " + " & ".join(cells) + r" \\")
with open(os.path.join(args.out, "table_v6_cpg.tex"), "w") as fh:
    fh.write("\n".join(lines) + "\n")

# catalogue-based sets (GWAS Catalog, genome-wide significant; 01-06): share of minor risk alleles
for pop, PK, _ in POPS[:2]:
    sys.argv = ["x", "--sets", os.path.join(B, "g_sets_flip"), "--annotation",
                os.path.join(B, "annotation_allpops.tsv"), "--out", "/tmp", "--pop", pop]
    ns = {"__file__": os.path.join(here, "08_trait_vs_diseases.py")}
    exec(compile(SRC, "08", "exec"), ns)
    for f in ("group_snps.tsv", "reference_snps.tsv"):
        d = ns["resolve"](ns["rd"](f))
        for g, x in d.groupby("group"):
            k = dict((a, b) for a, b, _ in GROUPS).get(g, "ref")
            ok = x["liab_freq"].between(0, 1, inclusive="neither") & (x["liab_freq"] != 0.5)
            m(f"CatF{k}{PK}", pc((x.loc[ok, "liab_freq"] < .5).mean()))
            m(f"CatN{k}{PK}", f"{int(ok.sum()):,}")

# raw counts (European and African frequencies, p < 1e-5)
lines = []
for pop, _, plab in POPS[:2]:
    grp, ref = store[pop]
    S = sets_at(grp, ref, 1e-5)
    first = True
    for k in ["WB", "INT", "SB", "ND", "COMP", "POOL", "ref"]:
        c = counts(S[k])
        o = odds(S[k])
        lab = NAMES[k].replace("$^a$", " (pooled)").replace("$^b$", "")
        lines.append(f"{plab if first else ''} & {lab} & {c['MD']} & {c['MA']} & {c['JD']} & {c['JA']} & "
                     f"{pc((c['MD'] + c['MA']) / max(sum(c.values()), 1))} & {o[0]:.2f}" + r" \\")
        first = False
    lines.append(r"\addlinespace")
with open(os.path.join(args.out, "table_v6_counts.tex"), "w") as fh:
    fh.write("\n".join(lines[:-1]) + "\n")

# trait table and GWAS metadata
cfg = pd.read_csv(os.path.join(B, "config", "sumstats.tsv"), sep="\t", comment="#")
log = pd.read_csv(os.path.join(B, "ss_sets", "ss_build_log.tsv"), sep="\t").set_index("trait")
TL = {"LS": "Life satisfaction", "PA": "Positive affect", "NEU": "Neuroticism", "DEPS": "Depressive symptoms",
      "MDD": "Major depression", "ANX": "Anxiety disorders", "PTSD": "PTSD", "SCZ": "Schizophrenia",
      "BIP": "Bipolar disorder", "ADHD": "ADHD", "ASD": "Autism", "AN": "Anorexia nervosa", "OCD": "OCD",
      "CAD": "Coronary artery disease", "T2D": "Type 2 diabetes", "IBD": "Inflammatory bowel disease",
      "AST": "Asthma", "BRCA": "Breast cancer", "RA": "Rheumatoid arthritis", "AF": "Atrial fibrillation",
      "PRCA": "Prostate cancer"}
GL = {"wellbeing_spectrum": "Well-being spectrum", "internalizing": "Internalizing",
      "sb": "Schizophrenia--bipolar", "neurodevelopmental": "Neurodevelopmental", "compulsive": "Compulsive",
      "reference_disease": "Other diseases"}
tf = {}
for pop in ("eur", "afr"):
    grp, ref = store[pop]
    sys.argv = ["x", "--sets", os.path.join(B, "g_sets_ss"), "--annotation",
                os.path.join(B, "annotation_ss_all.tsv"), "--out", "/tmp", "--pop", pop]
    ns = {"__file__": os.path.join(here, "08_trait_vs_diseases.py")}
    exec(compile(SRC, "08", "exec"), ns)
    trt = ns["resolve"](ns["rd"]("trait_snps.tsv"))
    for t, x in pd.concat([trt, ref]).groupby("trait"):
        ok = x["liab_freq"].between(0, 1, inclusive="neither") & (x["liab_freq"] != 0.5)
        k = int((x.loc[ok, "liab_freq"] < .5).sum())
        tf[(t, pop)] = (k / ok.sum(), int(ok.sum()), odds(x)[0])
lines, meta, last = [], [], None
for r in cfg.itertuples():
    x = leads[leads["trait"] == r.trait]
    if (r.trait, "eur") not in tf:
        continue
    fe, ne, oe = tf[(r.trait, "eur")]
    fa, na, _ = tf[(r.trait, "afr")]
    eff = f"{x['abs_effect'].median():.3f}" + ("$^c$" if r.scale == "beta" else "")
    lines.append(f"{GL[r.group] if r.group != last else ''} & {TL[r.trait]} & {len(x):,} & {eff} & "
                 f"{pc(fe)} & {pc(fa)} & {oe:.2f}" + r" \\")
    nmed = x["neff"].median()
    meta.append(f"{TL[r.trait]} & {r.study} & \\texttt{{{r.file.replace('_', chr(92) + '_')}}} & "
                f"{'--' if pd.isna(nmed) else f'{nmed:,.0f}'} & {int(log.loc[r.trait, 'n_below_p']):,} & "
                f"{len(x):,} & {'quantitative' if r.scale == 'beta' else 'case-control'}" + r" \\")
    last = r.group
with open(os.path.join(args.out, "table_v6_traits.tex"), "w") as fh:
    fh.write("\n".join(lines) + "\n")
with open(os.path.join(args.out, "table_v6_meta.tex"), "w") as fh:
    fh.write("\n".join(meta) + "\n")
for k in ["WB", "INT", "SB", "ND", "COMP"]:
    m(f"Lead{k}", macros.get(f"VN{k}EurA", "--"))
m("NLeadsAll", f"{len(leads):,}")
m("NLeadRsids", f"{leads['rsid'].nunique():,}")
m("NTraits", str(len(cfg)))
m("NRefTraits", str(int((cfg["group"] == "reference_disease").sum())))
wbex = leads[leads["trait"].isin(["NEU", "DEPS"])]
m("NflipWB", f"{int(store['eur'][0].query('group == \"wellbeing_spectrum\"')['trait'].isin(['NEU', 'DEPS']).sum()):,}")

# ---------------------------------------------------------------- figures
TEXT, TEXT2 = "#191919", "#666666"
COL = {"ref": "#6e6e6e", "WB": "#257de0", "INT": "#00b894", "SB": "#f47230", "POOL": "#191919"}
LAB = {"ref": "Other diseases", "WB": "Well-being spectrum", "INT": "Internalizing", "SB": "Schizophrenia–bipolar",
       "POOL": "Pooled (well-being,\ninternalizing,\nschizophrenia–bipolar)"}
MARK = {"eur": "o", "afr": "s", "eas": "D", "sas": "^", "amr": "v"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": 8, "axes.edgecolor": TEXT2,
                     "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "legend.frameon": False,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42})   # Arial/Helvetica >= 8 pt
fig, ax = plt.subplots(figsize=(5.2, 5.6))
y, ticks = 0.0, []
for i, k in enumerate(["ref", "WB", "INT", "SB", "POOL"]):
    top = y
    for pop, _, plab in POPS:
        r = rA[(rA["set"] == k) & (rA["pop"] == pop)].iloc[0]
        ax.plot([r.lo, r.hi], [y, y], color=COL[k], lw=1.5, solid_capstyle="round")
        ax.plot(r.f, y, marker=MARK[pop], ms=5.5, color=COL[k], mec="white", mew=0.9, ls="")
        star = "" if k == "ref" or r.p >= 0.05 else " *"
        ax.text(1.02, y, f"{pc(r.f)}%{star}  {plab}", transform=ax.get_yaxis_transform(), va="center",
                fontsize=8, color=TEXT2, clip_on=False)
        y += 1
    if i % 2 == 0:
        ax.axhspan(top - 0.5, y - 0.5, color="#f5f5f5", zorder=0, lw=0)
    n = int(rA[(rA["set"] == k) & (rA["pop"] == "eur")]["n"].iloc[0])
    ticks.append(((top + y - 1) / 2, f"{LAB[k]}\n(n = {n:,})"))
    y += 0.5
ax.axvline(0.5, color=TEXT2, lw=0.8, ls=":")
ax.set_xlim(0.42, 0.62)
ax.set_xticks([0.45, 0.5, 0.55, 0.6], ["45%", "50%", "55%", "60%"])
ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=8)
ax.set_ylim(y - 0.5, -1.4)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.text(0.495, -1.05, "← risk allele less often minor", fontsize=8, color=TEXT2, ha="right", va="center")
ax.text(0.505, -1.05, "more often minor →", fontsize=8, color=TEXT2, ha="left", va="center")
ax.set_xlabel("Lead SNPs whose risk allele is the minor allele\n(95% block-bootstrap CI)")
fig.tight_layout()
for e in ("pdf", "png"):
    fig.savefig(os.path.join(args.fig, f"Fig2_v6_minor_share.{e}"), dpi=200, bbox_inches="tight")
plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
for ax, (pop, PK, plab) in zip(axs, POPS[:2]):
    for j, (s, c, off, lab) in enumerate((("other", "#6e6e6e", -0.12, "Other diseases"),
                                          ("psychiatric", "#e0457b", 0.12, "Psychiatric disorders (case-control)"))):
        x = eb[(eb["pop"] == pop) & (eb["set"] == s)].sort_values("bin")
        ax.errorbar(x["bin"] + off, x["f"], yerr=[x["f"] - x["lo"], x["hi"] - x["f"]], fmt="o", ms=5, color=c,
                    mec="white", mew=0.8, elinewidth=1.3, capsize=0, label=lab)
    xx = eb[(eb["pop"] == pop) & (eb["set"] == "other")].sort_values("bin")
    labs = [f"{a:.3f}–\n{b:.3f}" if b < 1 else f">{a:.3f}" for a, b in xx[["emin", "emax"]].to_numpy()]
    ax.set_xticks(range(1, 6), labs, fontsize=6)
    ax.axhline(0.5, color=TEXT2, lw=0.8, ls=":")
    ax.set_ylim(0.38, 0.76)
    ax.set_yticks([0.4, 0.5, 0.6, 0.7], ["40%", "50%", "60%", "70%"])
    ax.set_xlabel("|log odds ratio| of the lead SNP (quintiles)")
    ax.set_title(f"{plab} frequencies", loc="left", fontsize=8, color=TEXT)
axs[0].set_ylabel("Risk allele is the minor allele")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, -0.06))
for i, ax in enumerate(axs):
    ax.text(-0.12, 1.06, "ab"[i], transform=ax.transAxes, fontsize=10, fontweight="bold")
fig.tight_layout()
for e in ("pdf", "png"):
    fig.savefig(os.path.join(args.fig, f"Fig3_v6_effect_bins.{e}"), dpi=200, bbox_inches="tight")
plt.close(fig)

with open(os.path.join(args.out, "v6_numbers.tex"), "w") as f, \
        open(os.path.join(args.out, "v6_numbers_placeholder.tex"), "w") as g:
    for k, v in macros.items():
        f.write(f"\\providecommand{{\\{k}}}{{}}\\renewcommand{{\\{k}}}{{{v}}}\n")
        g.write(f"\\providecommand{{\\{k}}}{{??}}\n")
print(f"wrote {len(macros)} macros")
