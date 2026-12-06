#!/usr/bin/env python3
"""Additional analyses for manuscript v7 (second external review).

1. Expected share of minor risk alleles without selection, given GWAS discovery
   power. In case-control GWAS, a minor risk allele is estimated with a smaller
   standard error than a minor protective allele of the same |log OR| (the risk
   allele is enriched in cases), so lead SNPs can show > 50% minor risk alleles
   without any selection. For each lead SNP we compare the discovery power of the
   observed configuration with that of the mirror configuration (same |log OR|,
   effect on the other allele) and take the probability that the risk allele is
   minor if both configurations were equally likely a priori. Quantitative
   traits: 0.5. Discovery frequencies: 1000 Genomes European.
2. Excess over this expectation (observed - expected) per set, block bootstrap.
3. Leave-one-disease-out reference.
4. Effect-size regression with block bootstrap, SNP- and disease-weighted.
5. Share of minor risk alleles by effect-size quintile with expected values and
   block-bootstrap intervals (Fig. 3).
6. Catalogue analysis with the three unverified discordant studies excluded.

Usage : python3 18_v7_analysis.py --base .. --out ../results_tex --fig ../figures
Output: v7_numbers.tex (+ placeholder), table_v7_*.tex, v7_*.tsv, Fig3_v7_effect_bins.*
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="..")
ap.add_argument("--out", default="../results_tex")
ap.add_argument("--fig", default="../figures")
ap.add_argument("--boot", type=int, default=10000)
ap.add_argument("--boot-reg", type=int, default=2000)
a7 = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))

# reuse loading code and helpers of 17_v6_analysis.py
src = open(os.path.join(here, "17_v6_analysis.py")).read()
src = src[:src.index("rows, store = [], {}")]
sys.argv = ["17", "--base", a7.base, "--out", a7.out, "--fig", a7.fig, "--boot", str(a7.boot)]
G = {"__file__": os.path.join(here, "17_v6_analysis.py"), "__name__": "x17"}
exec(compile(src, "17", "exec"), G)
load, Boot, POPS, GROUPS, MAIN3, CC = G["load"], G["Boot"], G["POPS"], G["GROUPS"], G["MAIN3"], G["CC"]
prune_by_distance, pv, pc, odds, bp = G["prune_by_distance"], G["pv"], G["pc"], G["odds"], G["bp"]
B = a7.base
rng = np.random.default_rng(11)
DIG = dict(zip("0123456789", ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]))
macros = {}


def m(k, v):
    macros["W" + "".join(DIG.get(ch, ch) for ch in k)] = v


# cases and controls (European ancestry) of each case-control GWAS: from the files
# where they report them, otherwise from the publication
NCC = {"MDD": (411752, 1586861, "file"), "ANX": (122083, 729602, "file"), "PTSD": (137136, 1085746, "publication"),
       "SCZ": (53386, 77258, "file"), "BIP": (59287, 781022, "file"), "ADHD": (38691, 186843, "file"),
       "ASD": (18381, 27969, "publication"), "AN": (16992, 55525, "file"), "OCD": (23493, 1114613, "file"),
       "CAD": (181522, 984168, "file"), "T2D": (154194, 278454, "file"), "IBD": (25042, 34915, "publication"),
       "AST": (64538, 329321, "publication"), "BRCA": (133384, 113789, "publication"),
       "RA": (22350, 74823, "publication"), "AF": (60620, 970216, "publication"),
       "PRCA": (79148, 61106, "publication")}
C5 = stats.norm.isf(1e-5 / 2)


def power(z, c=C5):
    return stats.norm.sf(c - z) + stats.norm.cdf(-c - z)


def vterm(p0, orr, phi):
    p1 = orr * p0 / (1 - p0 + orr * p0)
    return 1 / (phi * p1 * (1 - p1)) + 1 / ((1 - phi) * p0 * (1 - p0))


def expected_minor_eur(d, phi_mode="study", shrink=1.0):
    """P(risk allele is the European minor allele) under mirror-symmetric effects.
    Returns w_obs/(w_obs + w_alt) for the observed configuration."""
    f = d["f_eur"].to_numpy().clip(1e-4, 1 - 1e-4)
    b = d["abs_effect"].to_numpy() * shrink
    z = stats.norm.isf(d["p"].to_numpy() / 2) * shrink
    phi = np.array([0.5 if phi_mode == "half" else NCC[t][0] / (NCC[t][0] + NCC[t][1]) if t in NCC else np.nan
                    for t in d["trait"]])
    cc = (d["effect_scale"] == "logOR").to_numpy() & ~np.isnan(phi)
    w_obs = np.full(len(d), 0.5)
    o = np.exp(b[cc])
    ratio = np.sqrt(vterm(1 - f[cc], o, phi[cc]) / vterm(f[cc], o, phi[cc]))   # se_alt / se_obs
    po, pa = power(z[cc]), power(z[cc] / ratio)
    w_obs[cc] = po / (po + pa)
    return w_obs


# European frequency of each set's risk allele (discovery frequency)
store = {pop: load(pop) for pop, _, _ in POPS}
feur = pd.concat(store["eur"])[["trait", "rsid", "liab_freq"]].drop_duplicates(["trait", "rsid"]).rename(
    columns={"liab_freq": "f_eur"})


def prep(d, phi_mode="study", shrink=1.0):
    d = d.drop(columns=[c for c in ("f_eur",) if c in d]).merge(feur, on=["trait", "rsid"], how="left")
    w = expected_minor_eur(d, phi_mode, shrink)
    w = np.where(np.isnan(w), 0.5, w)            # no European frequency: no information
    eur_minor = d["f_eur"] < 0.5
    pop_minor = d["liab_freq"] < 0.5
    # expected: risk allele = observed allele with prob w_obs, = other allele with 1 - w_obs
    d["exp"] = np.where(pop_minor, w, 1 - w)
    d["exp"] = np.where(d["minor"].isna(), np.nan, d["exp"])
    d["excess"] = d["minor"] - d["exp"]
    d["exp_eurminor"] = np.where(eur_minor, w, 1 - w)
    return d


def sets(grp, ref):
    S = {k: grp[grp["group"] == g] for g, k, _ in GROUPS}
    S["POOL"] = prune_by_distance(grp[grp["group"].isin(MAIN3)].copy())
    S["ref"] = ref
    return S


class BootCol(Boot):
    """Block bootstrap of the mean of an arbitrary column (reference: equal weight per disease)."""

    def mean(self, name, col):
        d = self.sets[name].dropna(subset=[col])
        bi = lambda x: x["block"].map(self.idx).to_numpy()  # noqa: E731
        k = len(self.blocks)
        if name.startswith("ref"):
            out = []
            for _, x in d.groupby("trait"):
                n = np.bincount(bi(x), minlength=k).astype(float)
                s = np.bincount(bi(x), weights=x[col].to_numpy(), minlength=k)
                out.append((self.W @ s) / (self.W @ n))
            return np.mean(out, axis=0)
        n = np.bincount(bi(d), minlength=k).astype(float)
        s = np.bincount(bi(d), weights=d[col].to_numpy(), minlength=k)
        return (self.W @ s) / (self.W @ n)


def point(d, col, eq=False):
    d = d.dropna(subset=[col])
    return np.mean([x[col].mean() for _, x in d.groupby("trait")]) if eq else d[col].mean()


G["args"].boot = a7.boot
rows, per_snp = [], []
for pop, PK, plab in POPS:
    grp, ref = (prep(x) for x in store[pop])
    S = sets(grp, ref)
    bs = BootCol(S, seed=G["SEED"](pop, "A"))       # same draws as the main table (17)
    for k in ["ref", "WB", "INT", "SB", "ND", "COMP", "POOL"]:
        d = S[k]
        eq = k == "ref"
        r = dict(pop=pop, set=k, n=int(d["minor"].notna().sum()), f=point(d, "minor", eq), e=point(d, "exp", eq),
                 x=point(d, "excess", eq))
        xb = bs.mean(k, "excess")
        r.update(x_lo=np.nanpercentile(xb, 2.5), x_hi=np.nanpercentile(xb, 97.5))
        if k != "ref":
            diff = xb - bs.mean("ref", "excess")
            obs = r["x"] - point(S["ref"], "excess", True)
            r.update(dx=obs, dx_lo=np.nanpercentile(diff, 2.5), dx_hi=np.nanpercentile(diff, 97.5), p=bp(obs, diff))
        rows.append(r)
    # sensitivity of the expectation: equal case fraction; shrunken effects
    for lab, kw in (("Half", dict(phi_mode="half")), ("Shrink", dict(shrink=0.8))):
        g2, r2 = (prep(x, **kw) for x in store[pop])
        S2 = sets(g2, r2)
        for k in ("ref", "POOL"):
            m(f"E{lab}{k}{PK}", pc(point(S2[k], "exp", k == "ref")))
    if pop in ("eur", "afr"):
        for k in ("ref", "POOL", "WB", "INT", "SB", "ND", "COMP"):
            per_snp.append(S[k].assign(set=k, pop=pop))
    print("expected done", pop)
res = pd.DataFrame(rows)
res.to_csv(os.path.join(a7.out, "v7_expected.tsv"), sep="\t", index=False)
for r in res.itertuples():
    PK = dict((p, q) for p, q, _ in POPS)[r.pop]
    k = f"{r.set}{PK}"
    m(f"F{k}", pc(r.f))
    m(f"E{k}", pc(r.e))
    m(f"X{k}", f"{100 * r.x:+.1f}".replace("-", "$-$"))
    m(f"X{k}CI", f"{100 * r.x_lo:.1f} to {100 * r.x_hi:.1f}".replace("-", "$-$"))
    if not pd.isna(getattr(r, "p", np.nan)):
        m(f"DX{k}", f"{100 * r.dx:+.1f}".replace("-", "$-$"))
        m(f"DX{k}CI", f"{100 * r.dx_lo:.1f} to {100 * r.dx_hi:.1f}".replace("-", "$-$"))
        m(f"PX{k}", pv(r.p))
ee = res[res["set"] == "ref"]
m("ErefRange", f"{pc(ee['e'].min())}--{pc(ee['e'].max())}")
ep = res[res["set"] == "POOL"]
m("EpoolRange", f"{pc(ep['e'].min())}--{pc(ep['e'].max())}")
m("XrefRange", f"{100 * ee['x'].min():.1f}--{100 * ee['x'].max():.1f}")
m("NPXsig", str(int((ep["p"] < 0.05).sum())))
m("PXmin", pv(ep["p"].min()))
m("PXmax", pv(ep["p"].max()))

# table: observed, expected, excess per set (European and African)
NAMES = {"ref": "Other diseases$^a$", "WB": "Well-being spectrum$^c$", "INT": "Internalizing",
         "SB": "Schizophrenia--bipolar", "ND": "Neurodevelopmental", "COMP": "Compulsive", "POOL": "Pooled$^b$"}
lines = []
for k in ["ref", "WB", "INT", "SB", "ND", "COMP", "POOL"]:
    cells = []
    for pop in ("eur", "afr"):
        r = res[(res["pop"] == pop) & (res["set"] == k)].iloc[0]
        x = f"{100 * r.x:+.1f} ({100 * r.x_lo:.1f} to {100 * r.x_hi:.1f})".replace("-", "$-$")
        cells += [pc(r.f), pc(r.e), x, "--" if k == "ref" else pv(r.p)]
    lines.append(f"{NAMES[k]} & " + " & ".join(cells) + r" \\")
open(os.path.join(a7.out, "table_v7_expected.tex"), "w").write("\n".join(lines) + "\n")

# per-trait expected values (European) for the trait table
pt = pd.concat(per_snp)
pt_e = pt[(pt["pop"] == "eur")]
alltr = pd.concat([prep(x) for x in store["eur"]])
tr_exp = alltr.groupby("trait")["exp"].mean()
tr_exp.to_csv(os.path.join(a7.out, "v7_trait_expected.tsv"), sep="\t")
for t, v in tr_exp.items():
    m(f"Etr{t}", pc(v))

# trait table of v6 with the expected share (European) added after the European share
TLN = {"Life satisfaction": "LS", "Positive affect": "PA", "Neuroticism": "NEU", "Depressive symptoms": "DEPS",
       "Major depression": "MDD", "Anxiety disorders": "ANX", "PTSD": "PTSD", "Schizophrenia": "SCZ",
       "Bipolar disorder": "BIP", "ADHD": "ADHD", "Autism": "ASD", "Anorexia nervosa": "AN", "OCD": "OCD",
       "Coronary artery disease": "CAD", "Type 2 diabetes": "T2D", "Inflammatory bowel disease": "IBD",
       "Asthma": "AST", "Breast cancer": "BRCA", "Rheumatoid arthritis": "RA", "Atrial fibrillation": "AF",
       "Prostate cancer": "PRCA"}
out = []
for ln in open(os.path.join(a7.out, "table_v6_traits.tex")):
    c = [x.strip() for x in ln.rstrip().rstrip("\\").split("&")]
    c.insert(5, pc(tr_exp[TLN[c[1]]]))
    out.append(" & ".join(c) + r" \\")
open(os.path.join(a7.out, "table_v7_traits.tex"), "w").write("\n".join(out) + "\n")

# ---------------------------------------------------------------- leave one disease out
loo = []
for pop, PK, _ in POPS[:2]:
    grp, ref = (prep(x) for x in store[pop])
    S = sets(grp, ref)
    b2 = BootCol(S, seed=G["SEED"](pop, "A"))       # same draws as the main table (17)
    for dis in [None] + sorted(ref["trait"].unique()):
        key = "ref" if dis is None else "ref_wo_" + dis
        b2.sets[key] = S["ref"] if dis is None else S["ref"][S["ref"]["trait"] != dis]
        for col in ("minor", "excess"):
            diff = b2.mean("POOL", col) - b2.mean(key, col)
            obs = point(S["POOL"], col) - point(b2.sets[key], col, True)
            loo.append(dict(pop=pop, left_out=dis or "none", stat=col, ref=point(b2.sets[key], col, True),
                            diff=obs, p=bp(obs, diff)))
loo = pd.DataFrame(loo)
loo.to_csv(os.path.join(a7.out, "v7_leave_one_out.tsv"), sep="\t", index=False)
TL = {"CAD": "Coronary artery disease", "T2D": "Type 2 diabetes", "IBD": "Inflammatory bowel disease",
      "AST": "Asthma", "BRCA": "Breast cancer", "RA": "Rheumatoid arthritis", "AF": "Atrial fibrillation",
      "PRCA": "Prostate cancer", "none": "None (all eight)"}
lines = []
for dis in ["none"] + sorted(set(loo["left_out"]) - {"none"}):
    cells = []
    for pop in ("eur", "afr"):
        for col in ("minor", "excess"):
            r = loo[(loo["pop"] == pop) & (loo["left_out"] == dis) & (loo["stat"] == col)].iloc[0]
            v = pc(r.ref) if col == "minor" else f"{100 * r.ref:+.1f}".replace("-", "$-$")
            cells += [v, f"{100 * r['diff']:+.1f}".replace("-", "$-$"), pv(r.p)]
    lines.append(f"{TL[dis]} & " + " & ".join(cells) + r" \\")
open(os.path.join(a7.out, "table_v7_loo.tex"), "w").write("\n".join(lines) + "\n")
for pop, PK, _ in POPS[:2]:
    x = loo[(loo["pop"] == pop) & (loo["stat"] == "minor") & (loo["left_out"] != "none")]
    m(f"LOOrefMin{PK}", pc(x["ref"].min()))
    m(f"LOOrefMax{PK}", pc(x["ref"].max()))
    m(f"LOOdMin{PK}", f"{100 * x['diff'].min():+.1f}".replace("-", "$-$"))
    m(f"LOOdMax{PK}", f"{100 * x['diff'].max():+.1f}".replace("-", "$-$"))
    m(f"LOOpMin{PK}", pv(x["p"].min()))
    m(f"LOOpMax{PK}", pv(x["p"].max()))
    m(f"LOOnSig{PK}", str(int((x["p"] < 0.05).sum())))
xr = loo[(loo["stat"] == "minor") & loo["left_out"].isin(["RA", "AF"])]
m("LOOrefRAEur", pc(xr[(xr["pop"] == "eur") & (xr["left_out"] == "RA")]["ref"].iloc[0]))
m("LOOrefAFEur", pc(xr[(xr["pop"] == "eur") & (xr["left_out"] == "AF")]["ref"].iloc[0]))
# both RA and AF out (reviewer's example), EUR and AFR
for pop, PK, _ in POPS[:2]:
    grp, ref = (prep(x) for x in store[pop])
    S = sets(grp, ref)
    S2 = {"POOL": S["POOL"], "ref": S["ref"][~S["ref"]["trait"].isin(["RA", "AF"])]}
    b2 = BootCol(S2)
    diff = b2.mean("POOL", "minor") - b2.mean("ref", "minor")
    obs = point(S2["POOL"], "minor") - point(S2["ref"], "minor", True)
    m(f"NoRAAFref{PK}", pc(point(S2["ref"], "minor", True)))
    m(f"NoRAAFd{PK}", f"{100 * obs:+.1f}".replace("-", "$-$"))
    m(f"NoRAAFp{PK}", pv(bp(obs, diff)))


# ---------------------------------------------------------------- effect-size regression, block bootstrap
def clump_joint(x, win=500_000):
    """Greedy clumping by p within +-win on the same chromosome (GRCh38)."""
    x = x.sort_values("p")
    keep, taken = [], {}
    for i, r in zip(x.index, x.itertuples()):
        lst = taken.setdefault(r.chr, [])
        if all(abs(r.pos - q) > win for q in lst):
            keep.append(i)
            lst.append(r.pos)
    return x.loc[keep]


def logit_fit(X, y, w, it=25, off=None):
    beta = np.zeros(X.shape[1])
    off = 0 if off is None else off
    for _ in range(it):
        eta = X @ beta + off
        mu = 1 / (1 + np.exp(-eta))
        W = w * mu * (1 - mu)
        H = X.T @ (X * W[:, None]) + 1e-8 * np.eye(X.shape[1])
        g = X.T @ (w * (y - mu))
        step = np.linalg.solve(H, g)
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    return beta


reg = []
for pop, PK, plab in POPS[:2]:
    grp, ref = (prep(x) for x in store[pop])
    g = grp[grp["group"].isin(CC) & (grp["effect_scale"] == "logOR")].assign(psych=1.0)
    g = clump_joint(g)  # v26: shared psychiatric loci counted once
    r = ref[ref["effect_scale"] == "logOR"].assign(psych=0.0)
    d = pd.concat([g, r]).dropna(subset=["minor", "abs_effect"]).reset_index(drop=True)
    d["ebin"] = pd.qcut(d["abs_effect"], 5, labels=False)
    E = pd.get_dummies(d["ebin"], prefix="e", drop_first=True).astype(float).to_numpy()
    X0 = np.column_stack([np.ones(len(d)), d["psych"]])
    X1 = np.column_stack([X0, E])
    y = d["minor"].to_numpy()
    ex = d["exp"].clip(1e-4, 1 - 1e-4).to_numpy()
    OFF = np.log(ex / (1 - ex))
    # disease weights: each trait contributes equally within psychiatric and within other diseases
    ntr = d.groupby("trait")["rsid"].transform("size").to_numpy()
    wdis = 1 / ntr
    wdis = wdis * len(d) / wdis.sum()
    blocks = sorted(d["block"].unique())
    bidx = d["block"].map({b: i for i, b in enumerate(blocks)}).to_numpy()
    draws = rng.integers(0, len(blocks), size=(a7.boot_reg, len(blocks)))
    for wlab, wb in (("snp", np.ones(len(d))), ("dis", wdis)):
        for mlab, X, off in (("Un", X0, None), ("Adj", X1, None), ("AdjE", X1, OFF)):
            est = logit_fit(X, y, wb, off=off)[1]
            bt = np.array([logit_fit(X, y, wb * np.bincount(dr, minlength=len(blocks))[bidx], off=off)[1]
                           for dr in draws])
            lo, hi = np.nanpercentile(bt, [2.5, 97.5])
            p = bp(est, bt)
            reg.append(dict(pop=pop, weight=wlab, model=mlab, OR=np.exp(est), lo=np.exp(lo), hi=np.exp(hi), p=p))
            k = f"RG{mlab}{wlab.capitalize()}{PK}"
            m(k, f"{np.exp(est):.2f}")
            m(k + "CI", f"{np.exp(lo):.2f}--{np.exp(hi):.2f}")
            m(k + "P", pv(p))
    m(f"RGshareTtwoD{PK}", f"{100 * (r['trait'] == 'T2D').mean():.0f}")
    print("regression done", pop)
reg = pd.DataFrame(reg)
reg.to_csv(os.path.join(a7.out, "v7_regression.tsv"), sep="\t", index=False)
lines = []
for wlab, wname in (("snp", "Each lead SNP equally"), ("dis", "Each disease equally")):
    for mlab, mname in (("Un", "unadjusted"), ("Adj", "effect-size quintile"),
                        ("AdjE", "effect-size quintile and expectation$^a$")):
        cells = []
        for pop in ("eur", "afr"):
            r = reg[(reg["pop"] == pop) & (reg["weight"] == wlab) & (reg["model"] == mlab)].iloc[0]
            cells += [f"{r.OR:.2f} ({r.lo:.2f}--{r.hi:.2f})", pv(r.p)]
        lines.append(f"{wname}, {mname} & " + " & ".join(cells) + r" \\")
open(os.path.join(a7.out, "table_v7_regression.tex"), "w").write("\n".join(lines) + "\n")

# ---------------------------------------------------------------- Fig. 3: effect quintiles, expected, bootstrap CI
TEXT, TEXT2 = "#191919", "#666666"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": 8, "axes.edgecolor": TEXT2,
                     "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "legend.frameon": False,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42})   # Arial/Helvetica >= 8 pt
fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.4), sharey=True)
binrows = []
QEDGES = None  # v26: quintile edges from the European frame, reused for African frequencies
for ax, (pop, PK, plab) in zip(axs, POPS[:2]):
    grp, ref = (prep(x) for x in store[pop])
    g = grp[grp["group"].isin(CC) & (grp["effect_scale"] == "logOR")].assign(psych=1.0)
    g = clump_joint(g)  # v26: shared psychiatric loci counted once
    r = ref[ref["effect_scale"] == "logOR"].assign(psych=0.0)
    d = pd.concat([g, r]).dropna(subset=["minor", "abs_effect"]).reset_index(drop=True)
    if QEDGES is None:
        QEDGES = np.quantile(d["abs_effect"], [0.2, 0.4, 0.6, 0.8])
    d["ebin"] = np.digitize(d["abs_effect"], QEDGES)
    Sb = {f"{s}{b}": d[(d["psych"] == ps) & (d["ebin"] == b)] for s, ps in (("psy", 1.0), ("oth", 0.0))
          for b in range(5)}
    bb = BootCol(Sb)
    edges = d.groupby("ebin")["abs_effect"].agg(["min", "max"])
    for s, c, off, lab, mk in (("oth", "#6e6e6e", -0.13, "Other diseases", "o"),
                               ("psy", "#e0457b", 0.13, "Psychiatric disorders (case-control)", "s")):
        fs, los, his, es = [], [], [], []
        for b in range(5):
            x = Sb[f"{s}{b}"]
            fb = bb.mean(f"{s}{b}", "minor")
            fs.append(x["minor"].mean())
            los.append(np.nanpercentile(fb, 2.5))
            his.append(np.nanpercentile(fb, 97.5))
            es.append(x["exp"].mean())
            binrows.append(dict(pop=pop, set=s, bin=b + 1, n=len(x), f=fs[-1], lo=los[-1], hi=his[-1], e=es[-1],
                                emin=edges.loc[b, "min"], emax=edges.loc[b, "max"]))
        xs = np.arange(1, 6) + off
        ax.vlines(xs, los, his, color=c, lw=1.3)
        ax.plot(xs, fs, mk, ms=5, color=c, mec="white", mew=0.8, label=lab + ", observed")   # marker as well as colour
        ax.plot(xs, es, "_", ms=9, mew=1.6, color=c, label=lab + ", expected without selection")
    labs = [f"{a:.3f}–\n{b:.3f}" if b < 1 else f">{a:.3f}" for a, b in edges[["min", "max"]].to_numpy()]
    ax.set_xticks(range(1, 6), labs, fontsize=8)
    ax.axhline(0.5, color=TEXT2, lw=0.8, ls=":")
    ax.set_ylim(0.36, 0.84)
    ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8], ["40%", "50%", "60%", "70%", "80%"])
    ax.set_xlabel("|log odds ratio| of the lead SNP (quintiles)")
    ax.set_title(f"{plab} frequencies", loc="left", fontsize=8, color=TEXT)
axs[0].set_ylabel("Risk allele is the minor allele")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=1, fontsize=8, bbox_to_anchor=(0.5, -0.24))
for i, ax in enumerate(axs):
    ax.text(-0.12, 1.06, "ab"[i], transform=ax.transAxes, fontsize=10, fontweight="bold")
fig.tight_layout()
for e in ("pdf", "png"):
    fig.savefig(os.path.join(a7.fig, f"Fig3_v7_effect_bins.{e}"), dpi=200, bbox_inches="tight")
plt.close(fig)
binr = pd.DataFrame(binrows)
binr.to_csv(os.path.join(a7.out, "v7_effect_bins.tsv"), sep="\t", index=False)
for pop, PK, _ in POPS[:2]:
    for s, S_ in (("psy", "Psy"), ("oth", "Oth")):
        x = binr[(binr["pop"] == pop) & (binr["set"] == s)].sort_values("bin")
        m(f"Bin{S_}FLow{PK}", pc(x["f"].iloc[0]))
        m(f"Bin{S_}FHigh{PK}", pc(x["f"].iloc[-1]))
        m(f"Bin{S_}ELow{PK}", pc(x["e"].iloc[0]))
        m(f"Bin{S_}EHigh{PK}", pc(x["e"].iloc[-1]))
        m(f"Bin{S_}NHigh{PK}", f"{int(x['n'].iloc[-1]):,}")
        m(f"Bin{S_}NLow{PK}", f"{int(x['n'].iloc[0]):,}")
        m(f"Bin{S_}NAll{PK}", f"{int(x['n'].sum()):,}")
        m(f"Bin{S_}FHighCI{PK}", f"{pc(x['lo'].iloc[-1])}--{pc(x['hi'].iloc[-1])}")

# ---------------------------------------------------------------- catalogue: flip all five vs exclude three
SRC8 = open(os.path.join(here, "08_trait_vs_diseases.py")).read()
SRC8 = SRC8[:SRC8.index("trt = resolve(")]
cat = []
for setdir, lab in (("g_sets_flip", "flip"), ("g_sets_flip2", "excl")):
    for pop, PK, _ in POPS[:2]:
        sys.argv = ["x", "--sets", os.path.join(B, setdir), "--annotation", os.path.join(B, "annotation_allpops.tsv"),
                    "--out", "/tmp", "--pop", pop]
        ns = {"__file__": os.path.join(here, "08_trait_vs_diseases.py")}
        exec(compile(SRC8, "08", "exec"), ns)
        for f in ("group_snps.tsv", "reference_snps.tsv"):
            d = ns["resolve"](ns["rd"](f))
            ok = d["liab_freq"].between(0, 1, inclusive="neither") & (d["liab_freq"] != 0.5)
            d = d[ok]
            for gname, x in d.groupby("group"):
                k = dict((a, b) for a, b, _ in GROUPS).get(gname, "ref")
                o = odds(x)
                cat.append(dict(version=lab, pop=pop, set=k, n=len(x), f=(x["liab_freq"] < .5).mean(),
                                OR=o[0], lo=o[1], hi=o[2]))
cat = pd.DataFrame(cat)
cat.to_csv(os.path.join(a7.out, "v7_catalogue_versions.tsv"), sep="\t", index=False)
lines = []
for k in ["ref", "WB", "INT", "SB", "ND", "COMP"]:
    cells = []
    for lab in ("flip", "excl"):
        x = cat[(cat["version"] == lab) & (cat["set"] == k)].set_index("pop")
        if not len(x):
            cells += ["--"] * 5
            continue
        cells += [f"{int(x.loc['eur', 'n']):,}", pc(x.loc["eur", "f"]), pc(x.loc["afr", "f"]),
                  f"{x.loc['eur', 'OR']:.2f}", f"{x.loc['afr', 'OR']:.2f}"]
    lines.append(f"{NAMES[k].replace('$^c$', '')} & " + " & ".join(cells) + r" \\")
open(os.path.join(a7.out, "table_v7_catalogue.tex"), "w").write("\n".join(lines) + "\n")
for r in cat.itertuples():
    PK = dict((p, q) for p, q, _ in POPS)[r.pop]
    m(f"Cat{r.version}F{r.set}{PK}", pc(r.f))
    m(f"Cat{r.version}N{r.set}{PK}", f"{r.n:,}")

with open(os.path.join(a7.out, "v7_numbers.tex"), "w") as f, \
        open(os.path.join(a7.out, "v7_numbers_placeholder.tex"), "w") as g:
    for k, v in macros.items():
        f.write(f"\\providecommand{{\\{k}}}{{}}\\renewcommand{{\\{k}}}{{{v}}}\n")
        g.write(f"\\providecommand{{\\{k}}}{{??}}\n")
print(f"wrote {len(macros)} macros")

# ---------------------------------------------------------------- GWAS metadata table with cases and controls
cfg = pd.read_csv(os.path.join(B, "config", "sumstats.tsv"), sep="\t", comment="#")
blog = pd.read_csv(os.path.join(B, "ss_sets", "ss_build_log.tsv"), sep="\t").set_index("trait")
leads = pd.read_csv(os.path.join(B, "ss_sets", "ss_trait_leads.tsv"), sep="\t")
TLR = {v: k for k, v in TLN.items()}
SCALE = {"beta": "regression coefficient", "logOR": "log odds ratio"}
lines = []
for r in cfg.itertuples():
    nca, nco, src_ = NCC.get(r.trait, (None, None, None))
    cc_ = "--" if nca is None else f"{nca:,}"
    co_ = "--" if nco is None else f"{nco:,}"
    mark = "" if src_ in (None, "file") else "$^d$"
    sc = SCALE[r.scale] + (" (from $Z$)$^e$" if r.trait == "PTSD" else "")
    lines.append(f"{TLR[r.trait]} & {r.study} & \\texttt{{{r.file.replace('_', chr(92) + '_')}}} & {cc_}{mark} & "
                 f"{co_}{mark} & {int(blog.loc[r.trait, 'n_below_p']):,} & {int((leads['trait'] == r.trait).sum()):,} & "
                 f"{sc}" + r" \\")
open(os.path.join(a7.out, "table_v7_meta.tex"), "w").write("\n".join(lines) + "\n")
print("meta table written")
