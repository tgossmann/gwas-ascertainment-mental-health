#!/usr/bin/env python3
"""Numbers, tables and figures for the summary-statistics analysis (manuscript v5).

Reads the SNP sets of 14_prepare_ss.py (g_sets_ss), the combined annotation,
the flanking bases and the trait lead SNPs with effect sizes. For each 1000
Genomes population it computes the 2x2 odds ratio of the joint allele state
(risk allele minor/major within strata of derived allele frequency; see
09_fisher_2x2.py) per trait group, per trait and for the reference diseases
(each disease weighted equally: mean of the per-disease log odds ratios),
and compares groups with the reference.

Output (in --out, default ../results_tex):
  ss_numbers.tex       \\newcommand macros (prefix SS)
  table_ss_groups.tex  rows: odds ratio per group and population
  table_ss_traits.tex  rows: per trait (n, median |effect|, OR EUR, OR AFR)
  table_ss_cpg.tex     rows: non-CpG / CpG odds ratios
  ss_summary.tsv       all estimates
Figures (in --fig): Fig2_ss_odds_ratio, Fig3_ss_effect_bins (pdf, png)

Usage : python3 16_ss_summary.py --base .. --out ../results_tex --fig ../figures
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
args = ap.parse_args()
B = args.base
os.makedirs(args.out, exist_ok=True)
os.makedirs(args.fig, exist_ok=True)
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
fl = pd.read_csv(os.path.join(B, "flanks_all.tsv"), sep="\t", dtype=str).drop_duplicates("rsid")
leads = pd.read_csv(os.path.join(B, "ss_sets", "ss_trait_leads.tsv"), sep="\t")
macros = {}


DIG = dict(zip("0123456789", ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]))


def m(k, v):
    macros["SS" + "".join(DIG.get(ch, ch) for ch in k)] = v   # TeX macro names cannot contain digits


def pv(p):
    if pd.isna(p):
        return "--"
    if p < 0.001:
        return "<0.001"
    if p < 0.01:
        return f"{p:.3f}"
    return f"{p:.2f}" if p >= 0.1 else f"{p:.3f}".rstrip("0")


def load(pop):
    sys.argv = ["x", "--sets", os.path.join(B, "g_sets_ss"), "--annotation",
                os.path.join(B, "annotation_ss_all.tsv"), "--out", "/tmp", "--pop", pop]
    ns = {"__file__": os.path.join(here, "08_trait_vs_diseases.py")}
    exec(compile(SRC, "08", "exec"), ns)
    res = {f: ns["resolve"](ns["rd"](f)) for f in ("group_snps.tsv", "reference_snps.tsv", "trait_snps.tsv")}
    for k, d in res.items():
        d = d.merge(fl[["rsid", "context"]], on="rsid", how="left")
        L, M, R = d["context"].str[0], d["context"].str[1], d["context"].str[2]
        ok = d["context"].notna() & ((M == d["ref"]) | (M == d["alt"]))
        c = lambda a: ((a == "C") & (R == "G")) | ((a == "G") & (L == "C"))  # noqa: E731
        d["cpg"] = np.where(ok, (c(d["ref"]) | c(d["alt"])).astype(float), np.nan)
        res[k] = d.merge(leads[["trait", "rsid", "abs_effect", "effect_scale"]], on=["trait", "rsid"], how="left")
    return res["group_snps.tsv"], res["reference_snps.tsv"], res["trait_snps.tsv"]


def lor(d):
    c = d["cls"].value_counts()
    a, b, cc, e = (c.get("MD", 0) + .5, c.get("JA", 0) + .5, c.get("JD", 0) + .5, c.get("MA", 0) + .5)
    return np.log(a * e / (b * cc)), np.sqrt(1 / a + 1 / b + 1 / cc + 1 / e), len(d)


def refmean(ref):
    per = [lor(x) for _, x in ref.groupby("trait")]
    ls, ses = np.array([p[0] for p in per]), np.array([p[1] for p in per])
    return ls.mean(), np.sqrt((ses ** 2).sum()) / len(ls), len(ref)


def zp(a, b):
    return 2 * stats.norm.sf(abs(a[0] - b[0]) / np.hypot(a[1], b[1]))


def fmt(e):
    l, se = e[0], e[1]
    return np.exp(l), np.exp(l - 1.96 * se), np.exp(l + 1.96 * se)


rows, store = [], {}
for pop, PK, plab in POPS:
    grp, ref, trt = load(pop)
    store[pop] = (grp, ref, trt)
    o = refmean(ref)
    rows.append(dict(pop=pop, set="other diseases", subset="all", lor=o[0], se=o[1], n=o[2], p_vs_ref=np.nan))
    pooled = grp[grp["group"].isin(MAIN3)].copy()
    pooled["p"] = pooled["p"].astype(float)
    pooled["pos"] = pooled["pos"].astype(int)
    pooled = prune_by_distance(pooled)
    sets = [(g, grp[grp["group"] == g]) for g, _, _ in GROUPS] + [("pooled", pooled)]
    for name, d in sets:
        e = lor(d)
        rows.append(dict(pop=pop, set=name, subset="all", lor=e[0], se=e[1], n=e[2], p_vs_ref=zp(e, o)))
        for lab, sel in (("noncpg", 0.0), ("cpg", 1.0)):
            x = d[d["cpg"] == sel]
            ox = refmean(ref[ref["cpg"] == sel])
            e2 = lor(x)
            rows.append(dict(pop=pop, set=name, subset=lab, lor=e2[0], se=e2[1], n=e2[2], p_vs_ref=zp(e2, ox)))
    for lab, sel in (("noncpg", 0.0), ("cpg", 1.0)):
        ox = refmean(ref[ref["cpg"] == sel])
        rows.append(dict(pop=pop, set="other diseases", subset=lab, lor=ox[0], se=ox[1], n=ox[2], p_vs_ref=np.nan))
    # well-being spectrum vs internalizing: four-class test, f_minor difference, ratio of odds ratios
    a, b = grp[grp["group"] == "wellbeing_spectrum"], grp[grp["group"] == "internalizing"]
    tab = pd.crosstab(pd.concat([a, b])["cls"], np.r_[np.zeros(len(a)), np.ones(len(b))])
    m(f"FourWBvINT{PK}", pv(stats.chi2_contingency(tab)[1]))
    fa, fb = (a["liab_freq"] < .5).mean(), (b["liab_freq"] < .5).mean()
    half = 1.96 * np.sqrt(fa * (1 - fa) / len(a) + fb * (1 - fb) / len(b))
    m(f"FminWB{PK}", f"{100 * fa:.1f}")
    m(f"FminINT{PK}", f"{100 * fb:.1f}")
    m(f"FminDiff{PK}", f"{100 * (fa - fb):+.1f}".replace("+", "+").replace("-", "$-$"))
    m(f"FminHalf{PK}", f"{100 * half:.1f}")
    m(f"FminRef{PK}", f"{100 * (ref['liab_freq'] < .5).mean():.1f}")
    ea, eb = lor(a), lor(b)
    r_ = fmt((ea[0] - eb[0], np.hypot(ea[1], eb[1])))
    m(f"RatioWBINT{PK}", f"{r_[0]:.2f}")
    m(f"RatioWBINTCI{PK}", f"{r_[1]:.2f}--{r_[2]:.2f}")
    # CpG share
    if pop == "eur":
        m("CpGShareRef", f"{100 * ref['cpg'].mean():.0f}")
        m("CpGSharePsych", f"{100 * pooled['cpg'].mean():.0f}")
        ta = int(pooled["cpg"].sum()), int(pooled["cpg"].notna().sum())
        tb = int(ref["cpg"].sum()), int(ref["cpg"].notna().sum())
        m("CpGShareP", pv(stats.fisher_exact([[ta[0], ta[1] - ta[0]], [tb[0], tb[1] - tb[0]]])[1]))

res = pd.DataFrame(rows)
res["OR"], res["lo"], res["hi"] = np.exp(res["lor"]), np.exp(res["lor"] - 1.96 * res["se"]), np.exp(res["lor"] + 1.96 * res["se"])
res.to_csv(os.path.join(args.out, "ss_summary.tsv"), sep="\t", index=False)
KEY = {"other diseases": "OTH", "pooled": "POOL", **{g: k for g, k, _ in GROUPS}}
SUB = {"all": "", "noncpg": "NoCpG", "cpg": "CpG"}
for r in res.itertuples():
    k = f"OR{KEY[r.set]}{dict((p, q) for p, q, _ in POPS)[r.pop]}{SUB[r.subset]}"
    m(k, f"{r.OR:.2f}")
    m(k + "CI", f"{r.lo:.2f}--{r.hi:.2f}")
    m(k + "N", f"{int(r.n):,}")
    m(k + "P", pv(r.p_vs_ref))
pp = res[(res["set"] == "pooled") & (res["subset"] == "all")]
m("PoolPvsRefMin", pv(pp["p_vs_ref"].min()))
m("PoolPvsRefEur", pv(pp.loc[pp["pop"] == "eur", "p_vs_ref"].iloc[0]))
for g, k, _ in GROUPS + [("other diseases", "OTH", "")]:
    x = res[(res["set"] == g) & (res["subset"] == "all")]
    m(f"ORrange{k}", f"{x['OR'].min():.2f}--{x['OR'].max():.2f}")
fourp = [macros[f"SSFourWBvINT{q}"] for _, q, _ in POPS]
four_num = [float(v.replace("<", "")) for v in fourp]
m("FourMin", pv(min(four_num)))
m("FourMax", pv(max(four_num)))
nonc = res[(res["set"] == "pooled") & (res["subset"] != "all")]
m("PoolBelowRef", str(int(sum(
    r.lor < res[(res["set"] == "other diseases") & (res["subset"] == r.subset) & (res["pop"] == r.pop)]["lor"].iloc[0]
    for r in nonc.itertuples()))))
m("PoolSubsetTests", str(len(nonc)))

# ---------------------------------------------------------------- sizes and effect sizes
grp, ref, trt = store["eur"]
for g, k, _ in GROUPS:
    m(f"N{k}", f"{(grp['group'] == g).sum():,}")
m("NRef", f"{len(ref):,}")
m("NRefTraits", str(ref["trait"].nunique()))
lb = leads.copy()
log = pd.read_csv(os.path.join(B, "ss_sets", "ss_build_log.tsv"), sep="\t")
m("NTraits", str((log["status"].str.startswith("ok")).sum()))
m("NLeadsAll", f"{len(lb):,}")
m("NLeadRsids", f"{lb['rsid'].nunique():,}")
for t, x in lb.groupby("trait"):
    m(f"Eff{t}", f"{x['abs_effect'].median():.3f}")
    m(f"Lead{t}", f"{len(x):,}")
cc = lb[lb["effect_scale"] == "logOR"]
m("EffPsychMed", f"{cc[~cc['group'].eq('reference_disease')]['abs_effect'].median():.3f}")
m("EffRefMed", f"{cc[cc['group'].eq('reference_disease')]['abs_effect'].median():.3f}")
for pop, PK, _ in POPS[:2]:
    em = pd.read_csv(os.path.join(B, "g_results_ss" + ("" if pop == "eur" else f"_{pop}"), "effect_matched.tsv"),
                     sep="\t").set_index("comparison")
    r = em.loc["all psychiatric disorders vs other diseases"]
    m(f"EMUn{PK}", f"{r['ratio_of_OR_unadjusted']:.2f}")
    m(f"EMUnP{PK}", pv(r["p_unadjusted"]))
    m(f"EMAdj{PK}", f"{r['ratio_of_OR_effect_matched']:.2f}")
    m(f"EMAdjP{PK}", pv(r["p_effect_matched"]))
    eb = pd.read_csv(os.path.join(B, "g_results_ss" + ("" if pop == "eur" else f"_{pop}"), "effect_bins.tsv"), sep="\t")
    o = eb[eb["set"] == "other diseases"].sort_values("bin")
    m(f"BinRefLo{PK}", f"{o['OR'].iloc[0]:.2f}")
    m(f"BinRefHi{PK}", f"{o['OR'].iloc[-2:].min():.2f}--{o['OR'].iloc[-2:].max():.2f}")
    ps_ = eb[eb["set"] == "psychiatric"].sort_values("bin")
    m(f"BinPsychLowN{PK}", f"{int(ps_['n'].iloc[0]):,}")
    m(f"BinPsychHighN{PK}", f"{int(ps_['n'].iloc[-1]):,}")
    m(f"BinPsychN{PK}", f"{int(ps_['n'].sum()):,}")

# ---------------------------------------------------------------- tables
def cell(r):
    s = f"{r.OR:.2f} ({r.lo:.2f}--{r.hi:.2f})"
    return f"\\textbf{{{s}}}" if (r.lo > 1 or r.hi < 1) else s


lines = []
for name, lab in [("other diseases", "Other diseases$^a$")] + [(g, l) for g, _, l in GROUPS] + \
        [("pooled", "Pooled$^b$")]:
    x = res[(res["set"] == name) & (res["subset"] == "all")].set_index("pop")
    cells = [cell(x.loc[pop]) for pop, _, _ in POPS]
    lines.append(f"{lab} & {int(x.loc['eur', 'n']):,} & " + " & ".join(cells) + r" \\")
    if name != "other diseases":
        ps = [f"{{\\scriptsize $p={pv(x.loc[pop].p_vs_ref)}$}}" for pop, _, _ in POPS]
        lines.append(" & & " + " & ".join(ps) + r" \\[2pt]")
with open(os.path.join(args.out, "table_ss_groups.tex"), "w") as f:
    f.write("\n".join(lines) + "\n")

TL = {"LS": "Life satisfaction", "PA": "Positive affect", "NEU": "Neuroticism", "DEPS": "Depressive symptoms",
      "MDD": "Major depression", "ANX": "Anxiety disorders", "PTSD": "PTSD", "SCZ": "Schizophrenia",
      "BIP": "Bipolar disorder", "ADHD": "ADHD", "ASD": "Autism", "AN": "Anorexia nervosa", "OCD": "OCD",
      "CAD": "Coronary artery disease", "T2D": "Type 2 diabetes", "IBD": "Inflammatory bowel disease",
      "AST": "Asthma", "BRCA": "Breast cancer", "RA": "Rheumatoid arthritis", "AF": "Atrial fibrillation",
      "PRCA": "Prostate cancer"}
GL = {"wellbeing_spectrum": "Well-being spectrum", "internalizing": "Internalizing",
      "sb": "Schizophrenia--bipolar", "neurodevelopmental": "Neurodevelopmental", "compulsive": "Compulsive",
      "reference_disease": "Other diseases"}
cfg = pd.read_csv(os.path.join(B, "config", "sumstats.tsv"), sep="\t", comment="#")
lines, last = [], None
trait_or = {}
for pop in ("eur", "afr"):
    _, ref_, trt_ = store[pop]
    for t, x in pd.concat([trt_, ref_]).groupby("trait"):
        trait_or[(t, pop)] = fmt(lor(x))
for r in cfg.itertuples():
    x = lb[lb["trait"] == r.trait]
    if (r.trait, "eur") not in trait_or:
        continue
    oe, oa = trait_or[(r.trait, "eur")], trait_or[(r.trait, "afr")]
    eff = f"{x['abs_effect'].median():.3f}" + ("$^c$" if r.scale == "beta" else "")
    lines.append(f"{GL[r.group] if r.group != last else ''} & {TL[r.trait]} & {len(x):,} & {eff} & "
                 f"{oe[0]:.2f} ({oe[1]:.2f}--{oe[2]:.2f}) & {oa[0]:.2f} ({oa[1]:.2f}--{oa[2]:.2f})" + r" \\")
    last = r.group
with open(os.path.join(args.out, "table_ss_traits.tex"), "w") as f:
    f.write("\n".join(lines) + "\n")

lines = []
for name, lab in [("other diseases", "Other diseases$^a$")] + [(g, l) for g, _, l in GROUPS[:3]] + \
        [("pooled", "Pooled$^b$")]:
    cells = []
    for pop in ("eur", "afr"):
        for sub in ("noncpg", "cpg"):
            r = res[(res["set"] == name) & (res["subset"] == sub) & (res["pop"] == pop)].iloc[0]
            cells.append(f"{r.OR:.2f}" + ("" if pd.isna(r.p_vs_ref) else f" ({pv(r.p_vs_ref)})"))
    lines.append(f"{lab} & " + " & ".join(cells) + r" \\")
with open(os.path.join(args.out, "table_ss_cpg.tex"), "w") as f:
    f.write("\n".join(lines) + "\n")

# ---------------------------------------------------------------- figures
COL = {"other diseases": "#6e6e6e", "sb": "#f47230", "wellbeing_spectrum": "#257de0",
       "internalizing": "#00b894", "pooled": "#191919"}
LAB = {"other diseases": "Other diseases", "sb": "Schizophrenia–bipolar", "wellbeing_spectrum": "Well-being spectrum",
       "internalizing": "Internalizing", "pooled": "Psychiatric, pooled"}
MARK = {"eur": "o", "afr": "s", "eas": "D", "sas": "^", "amr": "v"}
TEXT, TEXT2 = "#191919", "#666666"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.edgecolor": TEXT2,
                     "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "legend.frameon": False, "pdf.fonttype": 42})
order = ["other diseases", "wellbeing_spectrum", "internalizing", "sb", "pooled"]
fig, ax = plt.subplots(figsize=(5.0, 4.6))
y, ticks = 0.0, []
for i, s in enumerate(order):
    top = y
    for pop, _, plab in POPS:
        r = res[(res["set"] == s) & (res["subset"] == "all") & (res["pop"] == pop)].iloc[0]
        ax.plot([r.lo, r.hi], [y, y], color=COL[s], lw=1.5, solid_capstyle="round")
        ax.plot(r.OR, y, marker=MARK[pop], ms=5.5, color=COL[s], mec="white", mew=0.9, ls="")
        star = "" if pd.isna(r.p_vs_ref) or r.p_vs_ref >= 0.05 else " *"
        ax.text(1.02, y, f"{r.OR:.2f}{star}  {plab}", transform=ax.get_yaxis_transform(), va="center",
                fontsize=6.3, color=TEXT2, clip_on=False)
        y += 1
    if i % 2 == 0:
        ax.axhspan(top - 0.5, y - 0.5, color="#f5f5f5", zorder=0, lw=0)
    n = int(res[(res["set"] == s) & (res["subset"] == "all") & (res["pop"] == "eur")]["n"].iloc[0])
    ticks.append(((top + y - 1) / 2, f"{LAB[s]}\n(n = {n:,})"))
    y += 0.5
ax.axvline(1, color=TEXT2, lw=0.8, ls=":")
ax.set_xscale("log")
ax.set_xlim(0.45, 2.6)
ax.set_xticks([0.5, 1, 1.5, 2], ["0.5", "1", "1.5", "2"])
ax.minorticks_off()
ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=7.5)
ax.set_ylim(y - 0.5, -1.4)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.text(0.95, -1.05, "← risk independent of frequency", fontsize=6.5, color=TEXT2, ha="right", va="center")
ax.text(1.05, -1.05, "risk alleles kept rare →", fontsize=6.5, color=TEXT2, ha="left", va="center")
ax.set_xlabel("Joint allele-state odds ratio (95% CI)")
fig.tight_layout()
for e in ("pdf", "png"):
    fig.savefig(os.path.join(args.fig, f"Fig2_ss_odds_ratio.{e}"), dpi=200, bbox_inches="tight")
plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
for ax, (pop, PK, plab) in zip(axs, POPS[:2]):
    eb = pd.read_csv(os.path.join(B, "g_results_ss" + ("" if pop == "eur" else f"_{pop}"), "effect_bins.tsv"), sep="\t")
    for j, (s, c, off) in enumerate((("other diseases", "#6e6e6e", -0.12), ("psychiatric", "#e0457b", 0.12))):
        x = eb[eb["set"] == s].sort_values("bin")
        ax.errorbar(x["bin"] + off, x["OR"], yerr=[x["OR"] - x["lo"], x["hi"] - x["OR"]], fmt="o", ms=5,
                    color=c, mec="white", mew=0.8, elinewidth=1.3, capsize=0,
                    label="Other diseases" if j == 0 else "Internalizing and schizophrenia–bipolar")
        for b, n, o in zip(x["bin"], x["n"], x["hi"]):
            ax.text(b + off, min(o, 4.6) * 1.04, f"{n}", ha="center", fontsize=5.5, color=c)
    lab = [f"{a:.3f}–\n{b:.3f}" if b < 1 else f">{a:.3f}" for a, b in
           eb[eb["set"] == "other diseases"].sort_values("bin")[["effect_min", "effect_max"]].to_numpy()]
    ax.set_xticks(range(1, len(lab) + 1), lab, fontsize=6)
    ax.axhline(1, color=TEXT2, lw=0.8, ls=":")
    ax.set_yscale("log")
    ax.set_ylim(0.3, 5.5)
    ax.set_yticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
    ax.minorticks_off()
    ax.set_xlabel("|log odds ratio| of the lead SNP (quintiles)")
    ax.set_title(f"{plab} frequencies", loc="left", fontsize=8, color=TEXT)
axs[0].set_ylabel("Joint allele-state odds ratio")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, -0.06))
for i, ax in enumerate(axs):
    ax.text(-0.12, 1.06, "ab"[i], transform=ax.transAxes, fontsize=10, fontweight="bold")
fig.tight_layout()
for e in ("pdf", "png"):
    fig.savefig(os.path.join(args.fig, f"Fig3_ss_effect_bins.{e}"), dpi=200, bbox_inches="tight")
plt.close(fig)

with open(os.path.join(args.out, "ss_numbers.tex"), "w") as f, \
        open(os.path.join(args.out, "ss_numbers_placeholder.tex"), "w") as g:
    for k, v in macros.items():
        f.write(f"\\providecommand{{\\{k}}}{{}}\\renewcommand{{\\{k}}}{{{v}}}\n")
        g.write(f"\\providecommand{{\\{k}}}{{??}}\n")
print(f"wrote {len(macros)} macros, 3 tables, 2 figures")

# ---------------------------------------------------------------- shared loci (11_upset.py on g_sets_ss)
up_f = os.path.join(args.out, "shared_loci_upset_ss.tsv")
if os.path.exists(up_f):
    up = pd.read_csv(up_f, sep="\t")
    sz = lambda n: int(up[up["groups"].str.contains(n, regex=False)]["n_loci"].sum())  # noqa: E731
    both = lambda a, b: int(up[up["groups"].str.contains(a, regex=False) &  # noqa: E731
                               up["groups"].str.contains(b, regex=False)]["n_loci"].sum())
    wb, it, sb = sz("Well-being spectrum"), sz("Internalizing"), sz("Schizophrenia–bipolar")
    extra = {"LociTotal": f"{up['n_loci'].sum():,}", "LociWB": f"{wb:,}", "LociINT": f"{it:,}", "LociSB": f"{sb:,}",
             "LociWBINT": str(both("Well-being spectrum", "Internalizing")),
             "LociWBINTPctWB": f"{100 * both('Well-being spectrum', 'Internalizing') / wb:.0f}",
             "LociINTSB": str(both("Internalizing", "Schizophrenia–bipolar")),
             "LociINTSBPctSB": f"{100 * both('Internalizing', 'Schizophrenia–bipolar') / sb:.0f}",
             "LociSBOnlyPct": f"{100 * int(up[up['groups'] == 'Schizophrenia–bipolar']['n_loci'].sum()) / sb:.0f}",
             "LociINTOnlyPct": f"{100 * int(up[up['groups'] == 'Internalizing']['n_loci'].sum()) / it:.0f}"}
    with open(os.path.join(args.out, "ss_numbers.tex"), "a") as f, \
            open(os.path.join(args.out, "ss_numbers_placeholder.tex"), "a") as g:
        for k, v in extra.items():
            f.write(f"\\providecommand{{\\SS{k}}}{{}}\\renewcommand{{\\SS{k}}}{{{v}}}\n")
            g.write(f"\\providecommand{{\\SS{k}}}{{??}}\n")
    print(extra)
