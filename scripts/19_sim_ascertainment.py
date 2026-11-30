#!/usr/bin/env python3
"""Calibration of the expected share of minor risk alleles without selection
(18_v7_analysis.py) in simulated case-control GWAS.

SNPs with minor allele frequencies log-uniform on [0.002, 0.5] and log odds ratios
of the minor allele with random sign (no selection); estimated effects drawn with
their sampling error; lead SNPs: p < 1e-5. Compares the observed share of minor
risk alleles with the expectation computed from estimated effects.

Usage: python3 19_sim_ascertainment.py --out ../results_tex
"""
import argparse
import os
import numpy as np
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="../results_tex")
args = ap.parse_args()
rng = np.random.default_rng(3)
C = stats.norm.isf(1e-5 / 2)


def V(p0, o, phi):
    p1 = o * p0 / (1 - p0 + o * p0)
    return 1 / (phi * p1 * (1 - p1)) + 1 / ((1 - phi) * p0 * (1 - p0))


def pw(z):
    return stats.norm.sf(C - z) + stats.norm.cdf(-C - z)


rows = []
for nca, nco, dist, lab in ((20000, 50000, "exp", "exponential"), (60000, 900000, "exp", "exponential"),
                            (150000, 280000, "exp", "exponential"), (20000, 50000, "t", "heavy-tailed"),
                            (60000, 900000, "t", "heavy-tailed")):
    n = 3_000_000
    N, phi = nca + nco, nca / (nca + nco)
    x = np.exp(rng.uniform(np.log(0.002), np.log(0.5), n))
    mag = rng.exponential(0.04, n) if dist == "exp" else np.abs(rng.standard_t(2, n)) * 0.02
    b = np.clip(mag, 0, 3) * rng.choice([-1, 1], n)
    se = np.sqrt(V(x, np.exp(b), phi) / (2 * N))
    bh = b + rng.normal(0, se)
    z = np.abs(bh) / se
    sel = z > C
    rm = (bh > 0)[sel]
    f = np.where(rm, x[sel], 1 - x[sel])
    bb, zz = np.abs(bh[sel]), z[sel]
    ratio = np.sqrt(V(1 - f, np.exp(bb), phi) / V(f, np.exp(bb), phi))
    w = pw(zz) / (pw(zz) + pw(zz / ratio))
    e = np.where(f < 0.5, w, 1 - w)
    top = bb > np.quantile(bb, 0.8)
    rows.append((nca, nco, lab, sel.sum(), rm.mean(), e.mean(), rm[top].mean(), e[top].mean()))
with open(os.path.join(args.out, "table_v7_simasc.tex"), "w") as fh:
    for r in rows:
        fh.write(f"{r[0]:,} & {r[1]:,} & {r[2]} & {r[3]:,} & {100*r[4]:.1f} & {100*r[5]:.1f} & "
                 f"{100*r[6]:.1f} & {100*r[7]:.1f} \\\\\n")
for r in rows:
    print(r)
