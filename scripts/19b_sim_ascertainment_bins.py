#!/usr/bin/env python3
"""Calibration of the discovery expectation by minor-allele-frequency bin (v11).

Simulated case-control GWAS without selection: minor allele frequencies
log-uniform on [0.002, 0.5]; log odds ratio of the minor allele with random
sign. Effect-size models: exponential, heavy-tailed (t2), and an 'alpha' model
in which effects are larger at low frequency (variance explained independent of
frequency, as often assumed for complex traits) -- the situation that produces
the strongest discovery asymmetry. Study designs: 20,000/50,000;
60,620/970,216 (the atrial fibrillation GWAS); 150,000/280,000.
Lead SNPs: p < 1e-5. For each bin of minor allele frequency (as in Table 2):
observed share of minor risk alleles, expectation from estimated effects (as in
the main analysis), expectation from true effects, and observed minus
expected (estimated) with a 95% confidence interval.

Usage : python3 19b_sim_ascertainment_bins.py --out ../results_tex
"""
import argparse
import os
import numpy as np
import pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="../results_tex")
ap.add_argument("--n", type=int, default=4_000_000)
args = ap.parse_args()
rng = np.random.default_rng(19)
C = stats.norm.isf(1e-5 / 2)
EDG = [0, 0.05, 0.1, 0.2, 0.3, 0.5]
LAB = ["$<$5\\%", "5--10\\%", "10--20\\%", "20--30\\%", "30--50\\%"]


def V(p0, o, phi):
    p1 = o * p0 / (1 - p0 + o * p0)
    return 1 / (phi * p1 * (1 - p1)) + 1 / ((1 - phi) * p0 * (1 - p0))


def pw(z):
    return stats.norm.sf(C - z) + stats.norm.cdf(-C - z)


def expected(f, b, z, phi):
    """P(risk allele is minor) given risk-allele frequency f, |log OR| b and |Z| z."""
    ratio = np.sqrt(V(1 - f, np.exp(b), phi) / V(f, np.exp(b), phi))
    w = pw(z) / (pw(z) + pw(z / ratio))
    return np.where(f < 0.5, w, 1 - w)


rows = []
for nca, nco in ((20000, 50000), (60620, 970216), (150000, 280000)):
    N, phi = nca + nco, nca / (nca + nco)
    for model in ("exponential", "heavy-tailed", "alpha"):
        x = np.exp(rng.uniform(np.log(0.002), np.log(0.5), args.n))           # minor allele frequency
        if model == "exponential":
            mag = rng.exponential(0.04, args.n)
        elif model == "heavy-tailed":
            mag = np.abs(rng.standard_t(2, args.n)) * 0.02
        else:
            mag = np.abs(rng.normal(0, 0.012, args.n)) / np.sqrt(2 * x * (1 - x))
        b = np.clip(mag, 0, 3) * rng.choice([-1, 1], args.n)                 # effect of the minor allele
        se = np.sqrt(V(x, np.exp(b), phi) / (2 * N))
        bh = b + rng.normal(0, se)
        z = np.abs(bh) / se
        sel = z > C
        rm = (bh > 0)[sel]                                                   # risk allele is minor
        f_risk = np.where(rm, x[sel], 1 - x[sel])
        e_est = expected(f_risk, np.abs(bh[sel]), z[sel], phi)
        # true effects: the risk allele and its frequency are fixed by the estimate; power from true |b|
        se_t = np.sqrt(V(f_risk, np.exp(np.abs(b[sel])), phi) / (2 * N))
        e_true = expected(f_risk, np.abs(b[sel]), np.abs(b[sel]) / se_t, phi)
        m = x[sel]
        for k in range(-1, 5):
            s = np.ones(len(m), bool) if k < 0 else (m > EDG[k]) & (m <= EDG[k + 1])
            if s.sum() < 50:
                continue
            dd = rm[s] - e_est[s]
            half = 1.96 * dd.std(ddof=1) / np.sqrt(s.sum())
            rows.append(dict(cases=nca, controls=nco, model=model, bin="all" if k < 0 else LAB[k],
                             n=int(s.sum()), obs=rm[s].mean(), exp_est=e_est[s].mean(),
                             exp_true=e_true[s].mean(), diff=dd.mean(), lo=dd.mean() - half, hi=dd.mean() + half))
    print("done", nca, nco)
r = pd.DataFrame(rows)
r.to_csv(os.path.join(args.out, "v11_sim_bins.tsv"), sep="\t", index=False)
lines, last = [], None
for x in r.itertuples():
    key = (x.cases, x.controls, x.model)
    head = f"{x.cases:,} / {x.controls:,} & {x.model}" if key != last else " & "
    if key != last and last is not None:
        lines.append(r"\addlinespace")
    lines.append(f"{head} & {x.bin} & {x.n:,} & {100 * x.obs:.1f} & {100 * x.exp_est:.1f} & {100 * x.exp_true:.1f} & "
                 f"{100 * x.diff:+.1f} ({100 * x.lo:.1f} to {100 * x.hi:.1f})".replace("-", "$-$") + r" \\")
    last = key
open(os.path.join(args.out, "table_v11_simbins.tex"), "w").write("\n".join(lines) + "\n")
low = r[r["bin"] == LAB[0]]
mx = low.loc[low["obs"].idxmax()]
with open(os.path.join(args.out, "v11_sim_numbers.tex"), "w") as f:
    def w(k, v):
        f.write(f"\\providecommand{{\\{k}}}{{}}\\renewcommand{{\\{k}}}{{{v}}}\n")
    w("ZSimLowObsMax", f"{100 * mx.obs:.1f}")
    w("ZSimLowExpMax", f"{100 * mx.exp_est:.1f}")
    w("ZSimAbsDiffMax", f"{100 * r['diff'].abs().max():.1f}")
    w("ZSimAbsDiffMaxLow", f"{100 * low['diff'].abs().max():.1f}")
    w("ZSimTrueEstMax", f"{100 * (r['exp_true'] - r['exp_est']).abs().max():.1f}")
pd.set_option("display.width", 200)
print(r.round(4).to_string())
