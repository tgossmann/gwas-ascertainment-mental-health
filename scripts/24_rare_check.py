#!/usr/bin/env python3
"""Residual excess of minor risk alleles at rare lead SNPs (v11).

Lead SNPs with European minor allele frequency < 5% (case-control traits):
excess of minor risk alleles over the discovery expectation, computed from
observed or from winner's-curse-corrected effects (22_matched_spectrum.py), for
other diseases, all psychiatric case-control groups, and psychiatric lead SNPs
from the six large GWAS only (schizophrenia, bipolar disorder, major depression,
ADHD, anxiety disorders, PTSD). Psychiatric minus other diseases, block
bootstrap over 5-Mb blocks (other diseases: each disease weighted equally).

Usage : python3 24_rare_check.py --out ../results_tex
"""
import argparse
import os
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="../results_tex")
ap.add_argument("--boot", type=int, default=10000)
a = ap.parse_args()
rng = np.random.default_rng(24)
LARGE = ["SCZ", "BIP", "MDD", "ADHD", "ANX", "PTSD"]
PSY = ["INT", "SB", "ND", "COMP"]
rows = []
for pop, plab in (("eur", "European"), ("afr", "African")):
    d = pd.read_csv(os.path.join(a.out, f"v8_matched_snps_{pop}.tsv.gz"), sep="\t")
    d = d[(d["maf"] < 0.05) & (d["effect_scale"] == "logOR")].dropna(subset=["minor"])
    blocks = sorted(d["block"].unique())
    bi = {b: i for i, b in enumerate(blocks)}
    W = np.stack([np.bincount(r, minlength=len(blocks)) for r in
                  rng.integers(0, len(blocks), size=(a.boot, len(blocks)))]).astype(float)

    def boot_mean(x, col, eq):
        if eq:
            out = []
            for _, y in x.groupby("trait"):
                idx = y["block"].map(bi).to_numpy()
                n = np.bincount(idx, minlength=len(blocks)).astype(float)
                s = np.bincount(idx, weights=y[col].to_numpy(), minlength=len(blocks))
                with np.errstate(invalid="ignore", divide="ignore"):
                    out.append((W @ s) / (W @ n))
            return np.nanmean(out, axis=0)
        idx = x["block"].map(bi).to_numpy()
        n = np.bincount(idx, minlength=len(blocks)).astype(float)
        s = np.bincount(idx, weights=x[col].to_numpy(), minlength=len(blocks))
        return (W @ s) / (W @ n)

    ref = d[d["set"] == "ref"]
    for sub, x in (("all", d[d["set"].isin(PSY)]), ("large", d[d["set"].isin(PSY) & d["trait"].isin(LARGE)])):
        for col in ("excess", "excess_c"):
            ro = np.mean([y[col].mean() for _, y in ref.groupby("trait")])
            dist = boot_mean(x, col, False) - boot_mean(ref, col, True)
            obs = x[col].mean() - ro
            p = min(1.0, 2 * min(np.nanmean(dist <= 0), np.nanmean(dist >= 0)) + 1 / a.boot)
            rows.append(dict(pop=pop, subset=sub, expectation="observed" if col == "excess" else "corrected",
                             n=len(x), f=x["minor"].mean(), e=x[col.replace("excess", "exp")].mean(),
                             x_psy=x[col].mean(), x_ref=ro, d=obs, lo=np.nanpercentile(dist, 2.5),
                             hi=np.nanpercentile(dist, 97.5), p=p,
                             traits=", ".join(f"{t}:{n}" for t, n in x["trait"].value_counts().items())))
r = pd.DataFrame(rows)
r.to_csv(os.path.join(a.out, "v11_rare_check.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250)
print(r.drop(columns="traits").round(4).to_string())
print(r[["pop", "subset", "traits"]].drop_duplicates().to_string())


def pv(p):
    return "<0.001" if p < 0.001 else (f"{p:.2f}" if p >= 0.1 else f"{p:.3g}")


def pp(x):
    return f"{100 * x:+.1f}".replace("-", "$-$")


lines = []
for sub, slab in (("all", "All psychiatric case-control GWAS"), ("large", "Six large GWAS$^a$")):
    for ex, elab in (("observed", "observed effects"), ("corrected", "corrected effects")):
        cells = []
        for pop in ("eur", "afr"):
            x = r[(r["pop"] == pop) & (r["subset"] == sub) & (r["expectation"] == ex)].iloc[0]
            cells += [str(x.n), f"{100 * x.f:.1f} / {100 * x.e:.1f}",
                      f"{pp(x.d)} ({pp(x.lo).replace('+', '')} to {pp(x.hi).replace('+', '')})", pv(x.p)]
        lines.append(f"{slab}, {elab} & " + " & ".join(cells) + r" \\")
open(os.path.join(a.out, "table_v11_rare.tex"), "w").write("\n".join(lines) + "\n")
with open(os.path.join(a.out, "v11_rare_numbers.tex"), "w") as f:
    for x in r.itertuples():
        k = f"ZRare{x.subset.capitalize()}{x.expectation.capitalize()}{'Eur' if x.pop == 'eur' else 'Afr'}"
        f.write(f"\\providecommand{{\\{k}}}{{}}\\renewcommand{{\\{k}}}{{{pp(x.d)}}}\n")
        f.write(f"\\providecommand{{\\{k}P}}{{}}\\renewcommand{{\\{k}P}}{{{pv(x.p)}}}\n")
        f.write(f"\\providecommand{{\\{k}N}}{{}}\\renewcommand{{\\{k}N}}{{{x.n}}}\n")
