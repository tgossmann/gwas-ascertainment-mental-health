#!/usr/bin/env python3
"""Write every number and the data tables quoted in the manuscript as LaTeX
files, so that the manuscript reads them directly (no hand-copied numbers).

Input : sets and results folders of the main analysis and three sensitivity
        analyses (see README):
          g_sets_flip, g_sets_exclude, g_sets_flip_w100000
          g_results_flip, g_results_exclude, g_results_flip_afr,
          g_results_flip_w100000
Output: <out>/numbers.tex          \\newcommand macros
        <out>/table_traits.tex     rows of Table 1
        <out>/table_tests.tex      rows of Table 2
        <out>/table_groups_sens.tex rows of Table S1
        <out>/numbers_placeholder.tex  the same macros set to ?? (for drafts)

Usage : python3 06_make_tex.py --base .. --out ../results_tex
"""
import argparse
import os
import numpy as np
import pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="..")
ap.add_argument("--out", default="../results_tex")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
B = args.base
G = {"wellbeing_spectrum": "WB", "internalizing": "INT", "sb": "SB",
     "neurodevelopmental": "ND", "compulsive": "COMP"}
SETTINGS = {"flip": "", "exclude": "Excl", "flip_afr": "Afr", "flip_w100000": "Hk"}
macros = {}


def m(name, value):
    macros[name] = value


def pct(x, d=1):
    return "--" if pd.isna(x) else f"{100 * x:.{d}f}"


def pv(p):
    if pd.isna(p):
        return "--"
    if p < 0.001:
        return "<0.001"
    if p < 0.01:
        return f"{p:.3f}"
    return f"{p:.2f}" if p >= 0.1 else f"{p:.3f}".rstrip("0")


def fisher_or(r):
    a, b, c, d = (r.MD + .5, r.JA + .5, r.JD + .5, r.MA + .5)
    return a * d / (b * c)


def num(x):
    return f"{int(x):,}"


def rd(path):
    return pd.read_csv(os.path.join(B, path), sep="\t")


# ---------------------------------------------------------------- data sets
log = rd("g_sets_flip/build_log.tsv")
step = dict(zip(log["step"], log["n"]))
m("CatRows", num(step["catalog rows"]))
m("CatSig", num(step["autosomal with GRCh38 position"]))
harm = rd("g_sets_flip/harmonised_all.tsv")
m("FocAssoc", num(len(harm)))
m("FocSNPs", num(harm["rsid"].nunique()))
m("FocStudies", num(harm["STUDY ACCESSION"].nunique()))
grp_sets = rd("g_sets_flip/group_snps.tsv")
for g, k in G.items():
    m(f"Lead{k}", num((grp_sets["group"] == g).sum()))
m("LeadAll", num(len(grp_sets)))
ref_sets = rd("g_sets_flip/reference_snps.tsv")
m("RefLead", num(len(ref_sets)))
m("RefTraits", num(ref_sets["trait"].nunique()))
w100 = rd("g_sets_flip_w100000/group_snps.tsv")
m("HkIncrease", f"{100 * (len(w100) / len(grp_sets) - 1):.0f}")

# ---------------------------------------------------------------- direction QC
qc = rd("g_sets_flip/study_qc.tsv")
qx = rd("g_sets_flip/study_qc_cross_trait.tsv")
inv_w = qc[qc["action"] != "keep"]
inv_x = qx[qx["action"] != "keep"]
m("InvStudies", str(len(inv_w) + len(inv_x)))
WORDS = "zero one two three four five six seven eight nine ten".split()
ni = len(inv_w) + len(inv_x)
m("InvStudiesWord", WORDS[ni] if ni < 11 else str(ni))
m("InvStudiesWordCap", (WORDS[ni] if ni < 11 else str(ni)).capitalize())
m("InvAssoc", num(inv_w["n_assoc"].sum() + inv_x["n_assoc"].sum()))
for r in inv_w.itertuples():
    tag = {"NEU": "Neu", "BIP": "Bip"}.get(r.trait, r.trait)
    m(f"Inv{tag}Study", r.study)
    m(f"Inv{tag}Assoc", num(r.n_assoc))
    m(f"Inv{tag}Comp", str(int(r.n_comparisons)))
m("InvWBAssoc", num(inv_x["n_assoc"].sum()))
m("InvWBStudies", ", ".join(sorted(inv_x["study"])))
m("InvWBCompMin", str(int(inv_x["n_comparisons"].min())))
m("InvWBCompMax", str(int(inv_x["n_comparisons"].max())))
okwb = qx[(qx["action"] == "keep") & (qx["trait"] == "SWB") & (qx["n_comparisons"] >= 5)]
m("OkWBComp", str(int(okwb["n_comparisons"].sum())) if len(okwb) else "--")

# ---------------------------------------------------------------- main results
res = "g_results_flip"
gs = rd(f"{res}/group_summary.tsv").set_index("set")
for g, k in G.items():
    if g not in gs.index:
        continue
    r = gs.loc[g]
    m(f"N{k}", num(r["n"]))
    for stat, s in (("f_minor", "Min"), ("f_derived", "Der")):
        m(f"{k}{s}", pct(r[stat]))
        m(f"{k}{s}Lo", pct(r[f"{stat}_lo"]))
        m(f"{k}{s}Hi", pct(r[f"{stat}_hi"]))
        m(f"{k}{s}Null", pct(r[f"null_{stat}"]))
        m(f"{k}{s}NullLo", pct(r[f"null_{stat}_lo"]))
        m(f"{k}{s}NullHi", pct(r[f"null_{stat}_hi"]))
    m(f"{k}MinP", pv(r["p_minor_vs_matched"]))
    m(f"{k}DerP", pv(r["p_derived_vs_matched"]))
    m(f"{k}MinPct", f"{100 * r['f_minor_pct_among_ref_traits']:.0f}")
    m(f"{k}Shared", f"{100 * r['share_shared_locus']:.0f}")
m("NAnnGroups", num(gs["n"].sum()))
tested = [g for g in ["wellbeing_spectrum", "internalizing", "sb", "neurodevelopmental"] if g in gs.index]
m("DerRangeLo", pct(gs.loc[tested, "f_derived"].min()))
m("DerRangeHi", pct(gs.loc[tested, "f_derived"].max()))
m("DerPMin", pv(gs.loc[tested, "p_derived_vs_matched"].min()))
# resolution of the main comparison (95% CI half-width of a difference)
n1, n2 = gs.loc["wellbeing_spectrum", "n"], gs.loc["internalizing", "n"]
m("Resolution", f"{100 * 1.96 * np.sqrt(0.25 / n1 + 0.25 / n2):.0f}")
m("DiffMin", pct(abs(gs.loc["wellbeing_spectrum", "f_minor"] - gs.loc["internalizing", "f_minor"])))
m("DiffDer", pct(abs(gs.loc["wellbeing_spectrum", "f_derived"] - gs.loc["internalizing", "f_derived"])))

ts = rd(f"{res}/trait_summary.tsv").set_index("set")
for t in ts.index:
    m(f"Trait{t}N", num(ts.loc[t, "n"]))
    m(f"Trait{t}Min", pct(ts.loc[t, "f_minor"]))

ref = rd(f"{res}/reference_traits_summary.tsv")
m("RefAnn", num(ref["n"].sum()))
m("RefTraitsAnn", str(len(ref)))
m("RefMinMed", pct(ref["f_minor"].median()))
m("RefMinQa", pct(ref["f_minor"].quantile(0.25)))
m("RefMinQb", pct(ref["f_minor"].quantile(0.75)))
m("RefDerMed", pct(ref["f_derived"].median()))
m("RefDerQa", pct(ref["f_derived"].quantile(0.25)))
m("RefDerQb", pct(ref["f_derived"].quantile(0.75)))

sl = rd(f"{res}/shared_loci.tsv")
pair = {("wellbeing_spectrum", "internalizing"): "WBINT", ("wellbeing_spectrum", "sb"): "WBSB",
        ("internalizing", "sb"): "INTSB"}
for r in sl.itertuples():
    k = pair.get((r.group_a, r.group_b))
    if k:
        m(f"Shared{k}N", str(int(r.n_shared_snps)))
        m(f"Shared{k}Same", str(int(round(r.share_same_risk_allele * r.n_shared_snps))))

pc = rd(f"{res}/profile_coarse.tsv")
low = pc[(pc["by"] == "maf") & (pc["bin_mid"] < 0.1)].set_index("set")
m("RefLowMafN", num(low.loc["reference_disease", "n"]))
m("RefLowMaf", pct(low.loc["reference_disease", "share"]))
mid = pc[(pc["by"] == "maf") & (pc["bin_mid"] > 0.1) & (pc["set"] == "reference_disease")]["share"]
m("RefHighMafLo", f"{100 * mid.min():.0f}")
m("RefHighMafHi", f"{100 * mid.max():.0f}")
lg = low.loc[[g for g in ["wellbeing_spectrum", "internalizing", "sb"] if g in low.index]]
m("GrpLowMafNLo", str(int(lg["n"].min())))
m("GrpLowMafNHi", str(int(lg["n"].max())))
m("GrpLowMafLo", pct(lg["share"].min()))
m("GrpLowMafHi", pct(lg["share"].max()))

dt = rd(f"{res}/daf_tests.tsv")
d = dt[(dt["b"] == "reference_disease") & (dt["stat"] == "maf") & dt["a"].isin(tested)]
m("MafGrpLo", f"{d['mean_a'].min():.2f}")
m("MafGrpHi", f"{d['mean_a'].max():.2f}")
m("MafRef", f"{d['mean_b'].iloc[0]:.2f}")
m("MafPMax", pv(d["mannwhitney_p"].max()))

# ---------------------------------------------------------------- tests (all settings)
TESTS = [("well-being spectrum vs internalizing", "WBvINT", "Well-being spectrum vs internalizing (1 df)"),
         ("heterogeneity among traits within wellbeing_spectrum", "WithinWB", "Traits within well-being spectrum"),
         ("heterogeneity among traits within internalizing", "WithinINT", "Traits within internalizing"),
         ("well-being spectrum vs sb", "WBvSB", "Well-being spectrum vs schizophrenia--bipolar (1 df)"),
         ("heterogeneity across groups", "Across", "Across groups$^a$ (3 df)")]
OUT = [("liab_minor", "Min", "minor"), ("liab_derived", "Der", "derived")]
tt = {}
for sname, pre in SETTINGS.items():
    t = rd(f"g_results_{sname}/group_tests.tsv")
    for subset, suf in (("all lead SNPs", ""), ("excluding shared loci", "NoSh")):
        tt[(pre, suf)] = t[t["subset"] == subset].set_index(["test", "outcome"])
        for test, key, _ in TESTS:
            for o, ok, _ in OUT:
                if (test, o) in tt[(pre, suf)].index:
                    m(f"{pre}P{key}{ok}{suf}", pv(tt[(pre, suf)].loc[(test, o), "p"]))
# minimum p of the main comparison across all settings
allp = [tt[(pre, suf)].loc[("well-being spectrum vs internalizing", o), "p"]
        for pre in SETTINGS.values() for suf in ("", "NoSh") for o, _, _ in OUT]
m("PWBvINTMinAll", pv(min(allp)))
main_within = [tt[("", s)].loc[(t, o), "p"] for t in (TESTS[1][0], TESTS[2][0]) for s in ("", "NoSh")
               for o, _, _ in OUT if (t, o) in tt[("", s)].index]
m("PWithinMinMain", pv(np.nanmin(main_within)))
# within-group tests reaching p < 0.05 anywhere
within = [(pre, suf, test, o) for (pre, suf), t in tt.items() for (test, o) in t.index
          if test.startswith("heterogeneity among traits")]
sig = [w for w in within if tt[(w[0], w[1])].loc[(w[2], w[3]), "p"] < 0.05]
m("NWithinTests", str(len(within)))
m("NWithinSig", str(len(sig)))
m("NTestsAll", str(sum(len(t) for t in tt.values())))
m("NSigAll", str(sum(int((t["p"] < 0.05).sum()) for t in tt.values())))
m("NSigExp", f"{0.05 * sum(len(t) for t in tt.values()):.1f}")

rows = []
for test, key, label in TESTS:
    for i, (o, ok, olab) in enumerate(OUT):
        vals = []
        for pre, suf in (("", ""), ("", "NoSh"), ("Excl", ""), ("Afr", ""), ("Hk", "")):
            t = tt[(pre, suf)]
            vals.append(pv(t.loc[(test, o), "p"]) if (test, o) in t.index else "--")
        rows.append(f"{label if i == 0 else ''} & {olab} & " + " & ".join(vals) + r" \\")
with open(os.path.join(args.out, "table_tests.tex"), "w") as f:
    f.write("\n".join(rows) + "\n")

# ---------------------------------------------------------------- sensitivity: group statistics
rows = []
LAB = {"flip": "Main analysis", "exclude": "Inverted studies excluded",
       "flip_afr": "African allele frequencies", "flip_w100000": "100\\,kb pruning window"}
for sname, pre in SETTINGS.items():
    s = rd(f"g_results_{sname}/group_summary.tsv").set_index("set")
    cells = []
    for g in ("wellbeing_spectrum", "internalizing", "sb"):
        r = s.loc[g]
        cells.append(f"{int(r['n'])} & {pct(r['f_minor'])} ({pct(r['null_f_minor'])}; {pv(r['p_minor_vs_matched'])})"
                     f" & {pct(r['f_derived'])} ({pv(r['p_derived_vs_matched'])})")
        if pre:
            m(f"{pre}{G[g]}Min", pct(r["f_minor"]))
            m(f"{pre}{G[g]}MinNull", pct(r["null_f_minor"]))
            m(f"{pre}{G[g]}MinP", pv(r["p_minor_vs_matched"]))
            m(f"{pre}{G[g]}Der", pct(r["f_derived"]))
            m(f"{pre}{G[g]}DerP", pv(r["p_derived_vs_matched"]))
    rows.append(f"{LAB[sname]} & " + " & ".join(cells) + r" \\")
with open(os.path.join(args.out, "table_groups_sens.tex"), "w") as f:
    f.write("\n".join(rows) + "\n")

# ---------------------------------------------------------------- Table 1: traits
tr = rd("g_sets_flip/trait_snps.tsv")
st = harm.groupby("trait")["STUDY ACCESSION"].nunique()
cfg = pd.read_csv(os.path.join(B, "config/traits.tsv"), sep="\t")
GL = {"wellbeing_spectrum": "Well-being spectrum", "internalizing": "Internalizing",
      "sb": "Schizophrenia--bipolar", "neurodevelopmental": "Neurodevelopmental",
      "compulsive": "Compulsive"}
TL = {"SWB": "Well-being$^a$", "NEU": "Neuroticism", "DEPS": "Depressive symptoms",
      "MDD": "Major depressive disorder", "ANX": "Anxiety disorders",
      "PTSD": "Post-traumatic stress disorder", "SCZ": "Schizophrenia", "BIP": "Bipolar disorder",
      "ASD": "Autism spectrum disorder", "ADHD": "ADHD", "AN": "Anorexia nervosa",
      "OCD": "Obsessive-compulsive disorder"}
rows, last = [], None
for r in cfg.itertuples():
    n_lead = int((tr["trait"] == r.trait).sum())
    n_ann = ts.loc[r.trait, "n"] if r.trait in ts.index else 0
    fm = pct(ts.loc[r.trait, "f_minor"]) if r.trait in ts.index and n_ann >= 5 else "--"
    fd = pct(ts.loc[r.trait, "f_derived"]) if r.trait in ts.index and n_ann >= 5 else "--"
    gl = GL[r.group] if r.group != last else ""
    last = r.group
    rows.append(f"{gl} & {TL[r.trait]} & {int(st.get(r.trait, 0))} & {n_lead} & {fm} & {fd}" + r" \\")
with open(os.path.join(args.out, "table_traits.tex"), "w") as f:
    f.write("\n".join(rows) + "\n")

# ---------------------------------------------------------------- joint allele state (2x2 odds ratios)
POPDIR = {"Eur": "g_results_flip", "Afr": "g_results_flip_afr", "Eas": "g_results_flip_eas",
          "Sas": "g_results_flip_sas", "Amr": "g_results_flip_amr"}
SETK = {"other diseases": "OTH", "sb": "SB", "wellbeing_spectrum": "WB", "internalizing": "INT",
        "neurodevelopmental": "ND"}
SUBK = {"all": "", "exclusive": "Ex", "transversions": "Tv", "transitions": "Ts"}
ortab = {}
for pk, d in POPDIR.items():
    f = os.path.join(B, d, "fisher_2x2_subsets.tsv")
    if not os.path.exists(f):
        continue
    t = rd(f"{d}/fisher_2x2_subsets.tsv")
    ortab[pk] = t
    for r in t.itertuples():
        k = f"OR{SETK[r.set]}{pk}{SUBK[r.subset]}"
        m(k, f"{r.OR:.2f}")
        m(k + "CI", f"{r.lo:.2f}--{r.hi:.2f}")
        m(k + "N", num(r.n))
        m(k + "P", pv(r.p_within))
    f2 = rd(f"{d}/fisher_2x2.tsv").set_index("set")
    m(f"PPoolVsOth{pk}", pv(f2.loc["wellbeing_spectrum + internalizing", "p_OR_vs_other"]))
    m(f"ORPool{pk}", f"{fisher_or(f2.loc['wellbeing_spectrum + internalizing']):.2f}")
    jt = rd(f"{d}/joint_state_tests.tsv").set_index("comparison")
    m(f"PFourWBvINT{pk}", pv(jt.loc["wellbeing_spectrum vs internalizing", "p_4class"]))
four = [rd(f"{d}/joint_state_tests.tsv").set_index("comparison").loc["wellbeing_spectrum vs internalizing", "p_4class"]
        for d in POPDIR.values() if os.path.exists(os.path.join(B, d, "joint_state_tests.tsv"))]
m("PFourMin", pv(min(four)))
m("PFourMax", pv(max(four)))
pools = [rd(f"{d}/fisher_2x2.tsv").set_index("set").loc["wellbeing_spectrum + internalizing", "p_OR_vs_other"]
         for d in POPDIR.values() if os.path.exists(os.path.join(B, d, "fisher_2x2.tsv"))]
m("NPops", str(len(four)))


# ---------------------------------------------------------------- CpG context (12_cpg.py)
cpgp = {}
for pk, d in POPDIR.items():
    f = os.path.join(B, d, "cpg.tsv")
    if not os.path.exists(f):
        continue
    t = rd(f"{d}/cpg.tsv").set_index("set")
    for g, k in SETK.items():
        if g not in t.index:
            continue
        for lab, kk in (("noncpg", "NoCpG"), ("cpg", "CpG")):
            m(f"OR{k}{pk}{kk}", f"{t.loc[g, 'OR_' + lab]:.2f}")
            m(f"OR{k}{pk}{kk}CI", f"{t.loc[g, 'lo_' + lab]:.2f}--{t.loc[g, 'hi_' + lab]:.2f}")
            m(f"OR{k}{pk}{kk}N", num(t.loc[g, 'n_' + lab]))
        if pk == "Eur":
            m(f"CpGShare{k}", f"{100 * t.loc[g, 'share_cpg']:.0f}")
            if g != "other diseases":
                m(f"CpGShareP{k}", pv(t.loc[g, "p_share_vs_other"]))
    # well-being spectrum vs internalizing, separately for CpG and non-CpG lead SNPs
    for lab, kk in (("noncpg", "NoCpG"), ("cpg", "CpG")):
        l1, l2 = np.log(t.loc["wellbeing_spectrum", "OR_" + lab]), np.log(t.loc["internalizing", "OR_" + lab])
        s1 = (np.log(t.loc["wellbeing_spectrum", "hi_" + lab]) - np.log(t.loc["wellbeing_spectrum", "lo_" + lab])) / 3.92
        s2 = (np.log(t.loc["internalizing", "hi_" + lab]) - np.log(t.loc["internalizing", "lo_" + lab])) / 3.92
        pval = 2 * stats.norm.sf(abs(l1 - l2) / np.hypot(s1, s2))
        cpgp.setdefault(kk, []).append(pval)
        m(f"PWBvINT{kk}{pk}", pv(pval))
    for g in ("wellbeing_spectrum", "internalizing"):
        ortab[pk] = pd.concat([ortab[pk], pd.DataFrame([
            dict(set=g, subset=sb, n=t.loc[g, "n_" + lab], OR=t.loc[g, "OR_" + lab],
                 lo=t.loc[g, "lo_" + lab], hi=t.loc[g, "hi_" + lab])
            for sb, lab in (("non-CpG", "noncpg"), ("CpG", "cpg"))])])
    ortab[pk] = pd.concat([ortab[pk], pd.DataFrame([
        dict(set=g, subset=sb, n=t.loc[g, "n_" + lab], OR=t.loc[g, "OR_" + lab],
             lo=t.loc[g, "lo_" + lab], hi=t.loc[g, "hi_" + lab])
        for g in ("other diseases", "sb") for sb, lab in (("non-CpG", "noncpg"), ("CpG", "cpg"))])])
if cpgp:
    m("PWBvINTCpGMin", pv(min(cpgp["CpG"])))
    m("PWBvINTCpGMax", pv(max(cpgp["CpG"])))
    m("PWBvINTNoCpGMin", pv(min(cpgp["NoCpG"])))

# Table: odds ratios, all populations
rows = []
for g, lab in (("other diseases", "Other diseases"), ("sb", "Schizophrenia--bipolar"),
               ("wellbeing_spectrum", "Well-being spectrum"), ("internalizing", "Internalizing")):
    for sbk, slab in (("all", "all loci"), ("exclusive", "exclusive loci"), ("transversions", "transversions"),
                      ("non-CpG", "non-CpG"), ("CpG", "CpG")):
        if g == "other diseases" and sbk == "exclusive":
            continue
        cells = []
        for pk in POPDIR:
            if pk not in ortab:
                continue
            r = ortab[pk][(ortab[pk]["set"] == g) & (ortab[pk]["subset"] == sbk)]
            if not len(r):
                cells.append("--")
                continue
            r = r.iloc[0]
            v = f"{r.OR:.2f} ({r.lo:.2f}--{r.hi:.2f})"
            cells.append(f"\\textbf{{{v}}}" if r.lo > 1 or r.hi < 1 else v)
        n = ortab["Eur"][(ortab["Eur"]["set"] == g) & (ortab["Eur"]["subset"] == sbk)].iloc[0].n
        rows.append(f"{lab if sbk == 'all' else ''} & {slab} & {int(n):,} & " + " & ".join(cells) + r" \\")
    rows.append(r"\addlinespace")
with open(os.path.join(args.out, "table_or.tex"), "w") as f:
    f.write("\n".join(rows[:-1]) + "\n")

# ---------------------------------------------------------------- shared loci (UpSet)
up = rd("results_tex/shared_loci_upset.tsv")
m("NLociTotal", num(up["n_loci"].sum()))
def sz(name):
    return int(up[up["groups"].str.contains(name, regex=False)]["n_loci"].sum())
def both(a, b):
    return int(up[up["groups"].str.contains(a, regex=False) & up["groups"].str.contains(b, regex=False)]["n_loci"].sum())
wbn, intn, sbn = sz("Well-being spectrum"), sz("Internalizing"), sz("Schizophrenia–bipolar")
wi = both("Well-being spectrum", "Internalizing")
m("LociWB", str(wbn)); m("LociINT", str(intn)); m("LociSB", str(sbn)); m("LociWBINT", str(wi))
m("LociWBINTPctWB", f"{100 * wi / wbn:.0f}"); m("LociWBINTPctINT", f"{100 * wi / intn:.0f}")
sbonly = int(up[up["groups"] == "Schizophrenia–bipolar"]["n_loci"].sum())
m("LociSBOnly", str(sbonly)); m("LociSBOnlyPct", f"{100 * sbonly / sbn:.0f}")
m("LociThree", str(int(up[up["groups"] == "Well-being spectrum & Internalizing & Schizophrenia–bipolar"]["n_loci"].sum())))

# ---------------------------------------------------------------- table of inverted studies
inv = pd.concat([inv_w.assign(check="same trait"), inv_x.assign(check="related traits")])
TN = {"SWB": "Well-being", "NEU": "Neuroticism", "BIP": "Bipolar disorder", "DEPS": "Depressive symptoms"}
with open(os.path.join(args.out, "table_inverted.tex"), "w") as f:
    for r in inv.sort_values(["trait", "study"]).itertuples():
        f.write(f"{TN.get(r.trait, r.trait)} & {r.study} & {int(r.n_assoc)} & {r.check} & 0 of {int(r.n_comparisons)} \\\\\n")

# ---------------------------------------------------------------- write macros
with open(os.path.join(args.out, "numbers.tex"), "w") as f, \
        open(os.path.join(args.out, "numbers_placeholder.tex"), "w") as g:
    f.write("% generated by 06_make_tex.py -- do not edit by hand\n")
    g.write("% placeholders: every macro of numbers.tex set to ??\n")
    for k, v in macros.items():
        f.write(f"\\providecommand{{\\{k}}}{{}}\\renewcommand{{\\{k}}}{{{v}}}\n")
        g.write(f"\\providecommand{{\\{k}}}{{??}}\n")
print(f"wrote {len(macros)} macros and 5 tables to {args.out}")
