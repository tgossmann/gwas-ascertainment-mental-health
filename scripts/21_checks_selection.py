#!/usr/bin/env python3
"""Checks of the large-effect psychiatric excess (after v7).

A. Large-effect excess restricted to the large psychiatric GWAS (schizophrenia,
   bipolar disorder, major depression, ADHD, anxiety, PTSD).
B. Effects corrected for winner's curse (conditional maximum likelihood given
   selection at p < 1e-5); expectation and quintiles recomputed.
C. Per-disorder excess against fecundity (Power et al. 2013, fertility ratio of
   patients, mean of men and women).

Excess = observed minus expected minor status (expected: discovery power,
18_v7_analysis.py). Block bootstrap over 5-Mb blocks.

Usage : python3 21_checks_selection.py --base .. --out ../results_tex --fig ../figures
"""
import argparse
import os
import sys
import zlib
import numpy as np
import pandas as pd
from scipy import stats, optimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="..")
ap.add_argument("--out", default="../results_tex")
ap.add_argument("--fig", default="../figures")
ap.add_argument("--boot", type=int, default=10000)
a21 = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "18_v7_analysis.py")).read()
src = src[:src.index("# trait table of v6 with the expected share")]
sys.argv = ["18", "--base", a21.base, "--out", "/tmp/v7tmp", "--fig", "/tmp/v7tmp", "--boot", "200"]
os.makedirs("/tmp/v7tmp", exist_ok=True)
H = {"__file__": os.path.join(here, "18_v7_analysis.py"), "__name__": "x18"}
exec(compile(src, "18", "exec"), H)
G = H["G"]
G["args"].boot = a21.boot
prep, BootCol, expected_minor_eur, store, POPS, CC = (H[k] for k in ("prep", "BootCol", "expected_minor_eur",
                                                                    "store", "POPS", "CC"))
pv, pc, bp, C5 = H["pv"], H["pc"], H["bp"], H["C5"]
B = a21.base
LARGE = ["SCZ", "BIP", "MDD", "ADHD", "ANX", "PTSD"]
DIG = dict(zip("0123456789", ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]))
macros = {}


def m(k, v):
    macros["X" + "".join(DIG.get(ch, ch) for ch in k)] = v


def sgn(x):
    return f"{100 * x:+.1f}".replace("-", "$-$")


def shrink_factor(z, c=C5):
    """Winner's-curse correction: mean of the conditional likelihood of the non-centrality
    given |Z| > c (Ghosh et al. 2008, mu-tilde), as a factor of z; |Z| > 12 uncorrected.
    v26: replaces the conditional MLE, which collapses towards zero just above the
    threshold and biased the corrected expectation towards 50% (25_check_wc_estimators.py)."""
    grid = np.linspace(0, 14, 2801)
    logden = np.log(stats.norm.sf(c - grid) + stats.norm.cdf(-c - grid))
    out = np.ones(len(z))
    for i, zz in enumerate(z):
        if np.isfinite(zz) and 0 < zz <= 12:
            ll = stats.norm.logpdf(zz - grid) - logden
            w = np.exp(ll - ll.max())
            out[i] = (w * grid).sum() / w.sum() / zz
    return out


def with_expectation(d, shrink=None):
    d = prep(d)
    if shrink is not None:
        z = stats.norm.isf(d["p"].to_numpy() / 2)
        s = shrink_factor(z)
        w = expected_minor_eur(d, "study", shrink=s)
        w = np.where(np.isnan(w), 0.5, w)
        d["exp"] = np.where(d["liab_freq"] < 0.5, w, 1 - w)
        d["exp"] = np.where(d["minor"].isna(), np.nan, d["exp"])
        d["excess"] = d["minor"] - d["exp"]
        d["abs_effect"] = d["abs_effect"] * s
    return d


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


def cc_frame(pop, shrink=None):
    grp, ref = (with_expectation(x, shrink) for x in store[pop])
    g = grp[grp["group"].isin(CC) & (grp["effect_scale"] == "logOR")].assign(psych=1.0)
    g = clump_joint(g)  # v26: psychiatric lead SNPs clumped jointly across the four groups
    r = ref[ref["effect_scale"] == "logOR"].assign(psych=0.0)
    return pd.concat([g, r]).dropna(subset=["minor", "abs_effect"]).reset_index(drop=True)


def top_contrast(d, edges, psy_traits=None, eq=False, seed=None):
    """Excess in the top effect quintile: psychiatric minus other; per SNP or each trait equally."""
    d = d.assign(ebin=np.digitize(d["abs_effect"], edges))
    top = d[d["ebin"] == 4]
    psy = top[top["psych"] == 1]
    if psy_traits is not None:
        psy = psy[psy["trait"].isin(psy_traits)]
    oth = top[top["psych"] == 0]
    pre = "ref" if eq else ""
    S = {pre + "psy": psy, "refoth" if eq else "oth": oth}
    b = BootCol(S, seed=seed)
    kp, ko = list(S)
    dist = b.mean(kp, "excess") - b.mean(ko, "excess")
    pt = lambda x: (np.mean([y["excess"].mean() for _, y in x.groupby("trait")]) if eq  # noqa: E731
                    else x["excess"].mean())
    obs = pt(psy) - pt(oth)
    return dict(n_psy=len(psy), n_oth=len(oth), f_psy=psy["minor"].mean(), e_psy=psy["exp"].mean(),
                f_oth=oth["minor"].mean(), e_oth=oth["exp"].mean(), x_psy=pt(psy), x_oth=pt(oth),
                d=obs, lo=np.nanpercentile(dist, 2.5), hi=np.nanpercentile(dist, 97.5), p=bp(obs, dist),
                traits=", ".join(f"{t}:{n}" for t, n in psy["trait"].value_counts().items()))


rows = []
EDGES = {}  # v26: quintile edges from the European frame, reused for other populations
for pop, PK, plab in POPS[:2]:
    for corr in ("observed", "corrected"):
        d = cc_frame(pop, shrink=True if corr == "corrected" else None)
        if corr not in EDGES:
            EDGES[corr] = np.quantile(d["abs_effect"], [0.2, 0.4, 0.6, 0.8])
        edges = EDGES[corr]
        for subset, tr in (("all", None), ("large", LARGE)):
            for eq in (False, True):
                r = top_contrast(d, edges, tr, eq,
                                 seed=zlib.crc32(f"21|{pop}|{corr}|{subset}|{eq}".encode()))
                r.update(pop=pop, effects=corr, subset=subset, weight="trait" if eq else "snp",
                         edge=edges[-1])
                rows.append(r)
    print("done", pop)
res = pd.DataFrame(rows)
res.to_csv(os.path.join(a21.out, "v8_top_quintile_checks.tsv"), sep="\t", index=False)
for r in res.itertuples():
    k = f"{'Obs' if r.effects == 'observed' else 'Cor'}{r.subset.capitalize()}{r.weight.capitalize()}" \
        f"{dict((p, q) for p, q, _ in POPS)[r.pop]}"
    m(f"D{k}", sgn(r.d))
    m(f"D{k}CI", f"{sgn(r.lo)} to {sgn(r.hi)}".replace("+", ""))
    m(f"P{k}", pv(r.p))
    m(f"N{k}", str(r.n_psy))
    m(f"Xp{k}", sgn(r.x_psy))
    m(f"Xo{k}", sgn(r.x_oth))

# ---------------------------------------------------------------- C. per-disorder excess vs fecundity
FR = {"SCZ": (0.23, 0.47), "ASD": (0.25, 0.48), "BIP": (0.75, 0.85), "MDD": (0.93, 1.00), "AN": (0.54, 0.81)}
SRC8 = open(os.path.join(here, "08_trait_vs_diseases.py")).read()
SRC8 = SRC8[:SRC8.index("trt = resolve(")]
leads = pd.read_csv(os.path.join(B, "ss_sets", "ss_trait_leads.tsv"), sep="\t")
trait_frames = {}
for pop in ("eur", "afr"):
    sys.argv = ["x", "--sets", os.path.join(B, "g_sets_ss"), "--annotation", os.path.join(B, "annotation_ss_all.tsv"),
                "--out", "/tmp", "--pop", pop]
    ns = {"__file__": os.path.join(here, "08_trait_vs_diseases.py")}
    exec(compile(SRC8, "08", "exec"), ns)
    t = ns["resolve"](ns["rd"]("trait_snps.tsv"))
    t = t.drop(columns=[c for c in ("p", "abs_effect", "effect_scale") if c in t]).merge(
        leads[["trait", "rsid", "p", "abs_effect", "effect_scale"]], on=["trait", "rsid"], how="left")
    t["pos"] = t["pos"].astype(int)
    lf = t["liab_freq"]
    t["minor"] = np.where(lf.isna() | (lf <= 0) | (lf >= 1) | (lf == 0.5), np.nan, (lf < 0.5).astype(float))
    t["block"] = t["chr"].astype(str) + ":" + (t["pos"] // 5e6).astype(int).astype(str)
    trait_frames[pop] = t
feur_t = trait_frames["eur"][["trait", "rsid", "liab_freq"]].rename(columns={"liab_freq": "f_eur_t"})
fec = []
for pop, PK, _ in POPS[:2]:
    t = trait_frames[pop].merge(feur_t, on=["trait", "rsid"], how="left")
    H["feur"] = feur_t.rename(columns={"f_eur_t": "f_eur"})      # discovery frequencies of trait-level leads
    t = H["prep"](t.drop(columns=["f_eur_t"]))
    edges = np.quantile(t.loc[t["effect_scale"] == "logOR", "abs_effect"].dropna(), [0.5])
    S = {tr: x for tr, x in t.groupby("trait")}
    S.update({tr + "_top": x[x["abs_effect"] > edges[0]] for tr, x in t.groupby("trait")})
    b = BootCol(S, seed=zlib.crc32(f"21|fecundity|{pop}".encode()))   # fixed seed (reproducible)
    for tr in sorted(t["trait"].unique()):
        for lab, key in (("all", tr), ("upper", tr + "_top")):
            x = S[key].dropna(subset=["excess"])
            if len(x) < 10:
                continue
            dist = b.mean(key, "excess")
            fr = FR.get(tr)
            fec.append(dict(pop=pop, trait=tr, subset=lab, n=len(x), f=x["minor"].mean(), e=x["exp"].mean(),
                            x=x["excess"].mean(), lo=np.nanpercentile(dist, 2.5), hi=np.nanpercentile(dist, 97.5),
                            fr=np.mean(fr) if fr else np.nan, group=x["group"].iloc[0] if "group" in x else ""))
fec = pd.DataFrame(fec)
fec.to_csv(os.path.join(a21.out, "v8_trait_excess.tsv"), sep="\t", index=False)
for pop, PK, _ in POPS[:2]:
    for lab in ("all", "upper"):
        x = fec[(fec["pop"] == pop) & (fec["subset"] == lab) & fec["fr"].notna()]
        rho = stats.spearmanr(1 - x["fr"], x["x"])
        pr = stats.pearsonr(1 - x["fr"], x["x"])
        m(f"Rho{lab.capitalize()}{PK}", f"{rho.statistic:.2f}")
        m(f"Rhop{lab.capitalize()}{PK}", pv(rho.pvalue))
        m(f"R{lab.capitalize()}{PK}", f"{pr.statistic:.2f}")
        m(f"Rp{lab.capitalize()}{PK}", pv(pr.pvalue))
        print(pop, lab, x[["trait", "n", "x", "lo", "hi", "fr"]].round(3).to_string(index=False),
              "rho", round(rho.statistic, 2), round(rho.pvalue, 3), "r", round(pr.statistic, 2), round(pr.pvalue, 3))

# figure: excess vs fecundity cost
TEXT2 = "#666666"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "pdf.fonttype": 42})
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.8), sharey=True)
NM = {"SCZ": "Schizophrenia", "ASD": "Autism", "BIP": "Bipolar disorder", "MDD": "Major depression",
      "AN": "Anorexia nervosa"}
for ax, (pop, PK, plab) in zip(axs, POPS[:2]):
    x = fec[(fec["pop"] == pop) & (fec["subset"] == "all") & fec["fr"].notna()]
    ax.errorbar(1 - x["fr"], x["x"], yerr=[x["x"] - x["lo"], x["hi"] - x["x"]], fmt="o", color="#e0457b",
                mec="white", ms=6, elinewidth=1.2, capsize=0)
    for r in x.itertuples():
        ax.annotate(f"{NM[r.trait]} ({r.n})", (1 - r.fr, r.x), xytext=(5, 3), textcoords="offset points",
                    fontsize=6.5, color=TEXT2)
    ax.axhline(0, color=TEXT2, lw=0.8, ls=":")
    ax.set_xlabel("Fecundity cost (1 $-$ fertility ratio of patients)")
    ax.set_title(f"{plab} frequencies", loc="left", fontsize=8)
    ax.set_xlim(0, 0.8)
axs[0].set_ylabel("Excess of minor risk alleles\n(observed $-$ expected)")
fig.tight_layout()
for e in ("pdf", "png"):
    fig.savefig(os.path.join(a21.fig, f"FigS_v8_fecundity.{e}"), dpi=200, bbox_inches="tight")
with open(os.path.join(a21.out, "v8_numbers.tex"), "w") as f, \
        open(os.path.join(a21.out, "v8_numbers_placeholder.tex"), "w") as g:
    for k, v in macros.items():
        f.write(f"\\providecommand{{\\{k}}}{{}}\\renewcommand{{\\{k}}}{{{v}}}\n")
        g.write(f"\\providecommand{{\\{k}}}{{??}}\n")
print(res[["pop", "effects", "subset", "weight", "n_psy", "n_oth", "f_psy", "e_psy", "f_oth", "e_oth",
           "x_psy", "x_oth", "d", "lo", "hi", "p"]].round(3).to_string())
print(res[["pop", "effects", "subset", "weight", "traits"]].to_string())
