#!/usr/bin/env python3
"""Macros and tables for manuscript v8 from the outputs of 21 and 22.

Inputs (results_tex): v8_matched_spectrum.tsv, v8_set_summary.tsv,
v8_matched_snps_{eur,afr}.tsv.gz, v8_top_quintile_checks.tsv, v8_trait_excess.tsv,
table_v7_traits.tex, table_v7_meta.tex; ss_sets_v8/ss_trait_leads.tsv,
ss_sets_quant/ss_build_log.tsv.
Output: v8_tex_numbers.tex (+ placeholder), table_v8_*.tex

Usage : python3 23_v8_tables.py --base .. --out ../results_tex
"""
import argparse
import os
import numpy as np
import pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="..")
ap.add_argument("--out", default="../results_tex")
a = ap.parse_args()
R, B = a.out, a.base
DIG = dict(zip("0123456789", ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]))
mac = {}


def m(k, v):
    mac["Y" + "".join(DIG.get(c, c) for c in k)] = v


def pv(p):
    if pd.isna(p):
        return "--"
    if p < 0.001:
        return "<0.001"
    return f"{p:.2f}" if p >= 0.1 else f"{p:.3g}"


def pp(x):
    return f"{100 * x:+.1f}".replace("-", "$-$")


def pc(x):
    return f"{100 * x:.1f}"


def clump(x, win=500_000):
    """Greedy clumping by p within +-win on the same chromosome (GRCh38)."""
    x = x.sort_values("p")
    keep, taken = [], {}
    for i, r in zip(x.index, x.itertuples()):
        lst = taken.setdefault(r.chr, [])
        if all(abs(r.pos - q) > win for q in lst):
            keep.append(i)
            lst.append(r.pos)
    return x.loc[keep]


PK = {"eur": "Eur", "afr": "Afr"}
NAMES = {"HGT": "Height", "WB": "Well-being spectrum", "INT": "Internalizing", "SB": "Schizophrenia--bipolar",
         "ND": "Neurodevelopmental", "COMP": "Compulsive", "ref": "Other diseases"}

# ---------------------------------------------------------------- matched comparison
ms = pd.read_csv(os.path.join(R, "v8_matched_spectrum.tsv"), sep="\t")
for r in ms[ms["stat"] != "excess_c"].itertuples():
    k = f"M{'F' if r.stat == 'minor' else 'X'}{r.set}{PK[r.pop]}"
    m(k, pp(r.diff))
    m(k + "CI", f"{pp(r.lo)} to {pp(r.hi)}".replace("+", ""))
    m(k + "P", pv(r.p))
lines = []
for k in ["HGT", "WB", "INT", "SB", "ND", "COMP"]:
    cells = []
    for pop in ("eur", "afr"):
        for st in ("minor", "excess"):
            r = ms[(ms["pop"] == pop) & (ms["stat"] == st) & (ms["set"] == k)].iloc[0]
            cells += [f"{pp(r['diff'])} ({pp(r.lo)} to {pp(r.hi)})".replace("+", "", 0) if False else
                      f"{pp(r['diff'])} ({pp(r.lo).replace('+', '')} to {pp(r.hi).replace('+', '')})", pv(r.p)]
    n = int(ms[(ms["pop"] == "eur") & (ms["set"] == k)]["n"].iloc[0])
    lines.append(f"{NAMES[k]} & {n:,} & " + " & ".join(cells) + r" \\")
open(os.path.join(R, "table_v8_matched.tex"), "w").write("\n".join(lines) + "\n")
x = ms[(ms["stat"] == "minor") & ~ms["set"].isin(["COMP", "ND"])]  # noqa
m("MabsMax", f"{100 * x['diff'].abs().max():.1f}")
m("MpMin", pv(x["p"].min()))

# ---------------------------------------------------------------- set summary (raw, expected)
ss = pd.read_csv(os.path.join(R, "v8_set_summary.tsv"), sep="\t")
for r in ss.itertuples():
    m(f"S{r.set}F{PK[r.pop]}", pc(r.f))
    m(f"S{r.set}E{PK[r.pop]}", pc(r.e))
    m(f"S{r.set}N{PK[r.pop]}", f"{r.n:,}")
    m(f"S{r.set}Maf{PK[r.pop]}", f"{r.maf_med:.2f}")
    m(f"S{r.set}Rare{PK[r.pop]}", f"{100 * r.maf_lt10:.0f}")

# ---------------------------------------------------------------- frequency bins
EDG = [0, 0.05, 0.1, 0.2, 0.3, 0.5]
LAB = ["$<$5\\%", "5--10\\%", "10--20\\%", "20--30\\%", "30--50\\%"]
lines = []
binrows = []
for pop in ("eur", "afr"):
    d = pd.read_csv(os.path.join(R, f"v8_matched_snps_{pop}.tsv.gz"), sep="\t")
    # v26: psychiatric lead SNPs clumped jointly across the four psychiatric groups
    # (as in 24_rare_check.py), so that a shared locus is counted once
    psy = clump(d[d["set"].isin(["INT", "SB", "ND", "COMP"])].dropna(subset=["minor"]))
    d = pd.concat([d[~d["set"].isin(["INT", "SB", "ND", "COMP"])], psy])
    d["cat"] = np.select([d["set"] == "ref", d["set"].isin(["INT", "SB", "ND", "COMP"]), d["set"] == "WB",
                          d["set"] == "HGT"], ["ref", "psy", "WB", "HGT"], "x")
    d["mb"] = pd.cut(d["maf"], EDG, labels=False, include_lowest=True)
    for b in range(5):
        cells = []
        for c in ("ref", "psy", "WB", "HGT"):
            y = d[(d["cat"] == c) & (d["mb"] == b)]
            binrows.append(dict(pop=pop, bin=b, cat=c, n=len(y), f=y["minor"].mean(), e=y["exp"].mean()))
            cells.append("--" if len(y) < 10 else f"{pc(y['minor'].mean())} / {pc(y['exp'].mean())} ({len(y)})")
        lines.append(f"{('European' if pop == 'eur' else 'African') if b == 0 else ''} & {LAB[b]} & "
                     + " & ".join(cells) + r" \\")
    lines.append(r"\addlinespace")
open(os.path.join(R, "table_v8_mafbins.tex"), "w").write("\n".join(lines[:-1]) + "\n")
br = pd.DataFrame(binrows)
br.to_csv(os.path.join(R, "v8_maf_bins.tsv"), sep="\t", index=False)
for pop in ("eur", "afr"):
    for c in ("ref", "psy", "WB", "HGT"):
        y = br[(br["pop"] == pop) & (br["cat"] == c)]
        m(f"B{c}Low{PK[pop]}", pc(y[y["bin"] == 0]["f"].iloc[0]))
        m(f"B{c}LowE{PK[pop]}", pc(y[y["bin"] == 0]["e"].iloc[0]))
        hi = y[y["bin"] >= 2]
        m(f"B{c}CommonMin{PK[pop]}", pc(hi["f"].min()))
        m(f"B{c}CommonMax{PK[pop]}", pc(hi["f"].max()))

# ---------------------------------------------------------------- top-quintile checks (21)
tq = pd.read_csv(os.path.join(R, "v8_top_quintile_checks.tsv"), sep="\t")
lines = []
for eff, elab in (("observed", "Observed effects"), ("corrected", "Corrected for winner's curse")):
    for sub, slab in (("all", "all psychiatric GWAS"), ("large", "large GWAS only$^a$")):
        cells = []
        for pop in ("eur", "afr"):
            r = tq[(tq["pop"] == pop) & (tq["effects"] == eff) & (tq["subset"] == sub) & (tq["weight"] == "snp")]
            r = r.iloc[0]
            cells += [str(r.n_psy), f"{pp(r.d)} ({pp(r.lo).replace('+', '')} to {pp(r.hi).replace('+', '')})", pv(r.p)]
        lines.append(f"{elab}, {slab} & " + " & ".join(cells) + r" \\")
open(os.path.join(R, "table_v8_topq.tex"), "w").write("\n".join(lines) + "\n")

# ---------------------------------------------------------------- per-disorder excess and fecundity
fe = pd.read_csv(os.path.join(R, "v8_trait_excess.tsv"), sep="\t")
TL = {"SCZ": "Schizophrenia", "ASD": "Autism", "AN": "Anorexia nervosa", "BIP": "Bipolar disorder",
      "MDD": "Major depression"}
FR = {"SCZ": (0.23, 0.47), "ASD": (0.25, 0.48), "BIP": (0.75, 0.85), "MDD": (0.93, 1.00), "AN": (0.54, 0.81)}
lines = []
for t in ["SCZ", "ASD", "AN", "BIP", "MDD"]:
    cells = [f"{FR[t][0]:.2f} / {FR[t][1]:.2f}"]
    for pop in ("eur", "afr"):
        r = fe[(fe["pop"] == pop) & (fe["trait"] == t) & (fe["subset"] == "all")].iloc[0]
        cells += [str(r.n), f"{pp(r.x)} ({pp(r.lo).replace('+', '')} to {pp(r.hi).replace('+', '')})"]
        m(f"Fec{t}{PK[pop]}", pp(r.x))
    lines.append(f"{TL[t]} & " + " & ".join(cells) + r" \\")
open(os.path.join(R, "table_v8_fecundity.tex"), "w").write("\n".join(lines) + "\n")
for pop in ("eur", "afr"):
    x = fe[(fe["pop"] == pop) & (fe["subset"] == "all") & fe["fr"].notna()]
    rho = stats.spearmanr(1 - x["fr"], x["x"]).statistic
    m(f"FecRho{PK[pop]}", f"{rho:.1f}".replace("-", "$-$"))

# ---------------------------------------------------------------- trait and metadata tables with height
leads = pd.read_csv(os.path.join(B, "ss_sets_v8", "ss_trait_leads.tsv"), sep="\t")
h = leads[leads["trait"] == "HGT"]
de = pd.read_csv(os.path.join(R, "v8_matched_snps_eur.tsv.gz"), sep="\t")
da = pd.read_csv(os.path.join(R, "v8_matched_snps_afr.tsv.gz"), sep="\t")
he, ha = de[de["trait"] == "HGT"], da[da["trait"] == "HGT"]
c = he["cls"].value_counts()
orh = ((c.get("MD", 0) + .5) * (c.get("MA", 0) + .5)) / ((c.get("JD", 0) + .5) * (c.get("JA", 0) + .5))
row = (f"Quantitative control & Height & {len(h):,} & {h['abs_effect'].median():.3f}$^c$ & {pc(he['minor'].mean())} & "
       f"50.0 & {pc(ha['minor'].mean())} & {orh:.2f}" + r" \\")
t7 = open(os.path.join(R, "table_v7_traits.tex")).read().rstrip("\n").split("\n")
i = max(j for j, ln in enumerate(t7) if ln.startswith("Compulsive") or ln.startswith(" & OCD"))
t8 = t7[:i + 1] + [row] + t7[i + 1:]
open(os.path.join(R, "table_v8_traits.tex"), "w").write("\n".join(t8) + "\n")
blog = pd.read_csv(os.path.join(B, "ss_sets_quant", "ss_build_log.tsv"), sep="\t").set_index("trait")
meta = open(os.path.join(R, "table_v7_meta.tex")).read().rstrip("\n").split("\n")
i = max(j for j, ln in enumerate(meta) if ln.startswith("OCD"))
mrow = (f"Height & GIANT & \\texttt{{HGT\\_Yengo2022\\_EUR.tsv.gz}} & \\multicolumn{{2}}{{c}}{{$N$={h['neff'].median():,.0f}}} & "
        f"{int(blog.loc['HGT', 'n_below_p']):,} & {len(h):,} & regression coefficient (SD)" + r" \\")
meta = meta[:i + 1] + [mrow] + meta[i + 1:]
open(os.path.join(R, "table_v8_meta.tex"), "w").write("\n".join(meta) + "\n")
m("HGTn", f"{len(h):,}")
m("HGTN", f"{h['neff'].median() / 1e6:.1f}")

with open(os.path.join(R, "v8_tex_numbers.tex"), "w") as f, open(os.path.join(R, "v8_tex_numbers_placeholder.tex"),
                                                                 "w") as g:
    for k, v in mac.items():
        f.write(f"\\providecommand{{\\{k}}}{{}}\\renewcommand{{\\{k}}}{{{v}}}\n")
        g.write(f"\\providecommand{{\\{k}}}{{??}}\n")
print(len(mac), "macros")

# ---------------------------------------------------------------- v11: matched comparison at three thresholds
thr_rows = []
for tag, tl in (("v8", "$10^{-5}$"), ("v11t6", "$10^{-6}$"), ("v11t8", "$5\\times10^{-8}$")):
    x = pd.read_csv(os.path.join(R, f"{tag}_matched_spectrum.tsv"), sep="\t")
    x["thr"] = tl
    thr_rows.append(x)
thr = pd.concat(thr_rows)
lines = []
for k in ["HGT", "WB", "INT", "SB", "ND", "COMP"]:
    first = True
    for tl in ("$10^{-5}$", "$10^{-6}$", "$5\\times10^{-8}$"):
        cells = []
        for pop in ("eur", "afr"):
            for st in ("minor", "excess_c"):
                r = thr[(thr["thr"] == tl) & (thr["pop"] == pop) & (thr["stat"] == st) & (thr["set"] == k)].iloc[0]
                cells += [f"{pp(r['diff'])}", pv(r.p)]
        n = int(thr[(thr["thr"] == tl) & (thr["pop"] == "eur") & (thr["set"] == k)]["n"].iloc[0])
        lines.append(f"{NAMES[k] if first else ''} & {tl} & {n:,} & " + " & ".join(cells) + r" \\")
        first = False
    lines.append(r"\addlinespace")
open(os.path.join(R, "table_v11_thresholds.tex"), "w").write("\n".join(lines[:-1]) + "\n")
st = thr[(thr["thr"] != "$10^{-5}$") & thr["set"].isin(["HGT", "WB", "INT", "SB"])]
m("ThrPmin", pv(st["p"].min()))
m("ThrAbsMax", f"{100 * st['diff'].abs().max():.1f}")
sc = thr[(thr["thr"] != "$10^{-5}$") & (thr["set"] == "COMP")]
m("ThrCompPmin", pv(sc["p"].min()))
for tl, key in (("$10^{-6}$", "Six"), ("$5\\times10^{-8}$", "Eight")):
    for k in ["WB", "INT", "SB", "HGT"]:
        n = int(thr[(thr["thr"] == tl) & (thr["pop"] == "eur") & (thr["set"] == k)]["n"].iloc[0])
        m(f"ThrN{k}{key}", f"{n:,}")
mc = ms[(ms["stat"] == "excess_c")]
for r in mc.itertuples():
    k = f"MC{r.set}{PK[r.pop]}"
    m(k, pp(r.diff))
    m(k + "P", pv(r.p))
with open(os.path.join(R, "v8_tex_numbers.tex"), "w") as f, open(os.path.join(R, "v8_tex_numbers_placeholder.tex"),
                                                                 "w") as g:
    for k, v in mac.items():
        f.write(f"\\providecommand{{\\{k}}}{{}}\\renewcommand{{\\{k}}}{{{v}}}\n")
        g.write(f"\\providecommand{{\\{k}}}{{??}}\n")
print(len(mac), "macros (with v11 additions)")
