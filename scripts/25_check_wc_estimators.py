#!/usr/bin/env python3
"""Check of the winner's-curse correction used for the 'corrected' expectation (v26).

Internal review (Dec 2026): the conditional maximum-likelihood estimate (Ghosh et
al. 2008) of the non-centrality, bounded to [0, |Z|], collapses towards zero just
above the threshold; with near-zero corrected effects both allele configurations
have power close to alpha, so the corrected expectation is pulled towards 50%.

Simulated case-control GWAS without selection (as in 19b). For lead SNPs
(p < 1e-5) the expected share of minor risk alleles is computed from
  est  : estimated effects (main analysis)
  true : true effects
  mle  : conditional MLE (current 'corrected' analysis)
  mean : mean of the normalised conditional likelihood (Ghosh et al. 2008, mu-tilde)
  mse  : average of mle and mean (Ghosh et al. 2008, mu-bar)
and compared with the observed share, by minor-allele-frequency bin. Also the
error of the corrected |Z| against the true non-centrality.

Usage : python3 25_check_wc_estimators.py --out ../results_tex
"""
import argparse
import os
import numpy as np
import pandas as pd
from scipy import stats, optimize

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="../results_tex")
ap.add_argument("--n", type=int, default=2_000_000)
args = ap.parse_args()
rng = np.random.default_rng(25)
C = stats.norm.isf(1e-5 / 2)
EDG = [0, 0.05, 0.1, 0.2, 0.3, 0.5]
LAB = ["<5%", "5-10%", "10-20%", "20-30%", "30-50%"]
GRID = np.linspace(0, 14, 2801)


def V(p0, o, phi):
    p1 = o * p0 / (1 - p0 + o * p0)
    return 1 / (phi * p1 * (1 - p1)) + 1 / ((1 - phi) * p0 * (1 - p0))


def pw(z):
    return stats.norm.sf(C - z) + stats.norm.cdf(-C - z)


def expected(f, b, z, phi):
    ratio = np.sqrt(V(1 - f, np.exp(b), phi) / V(f, np.exp(b), phi))
    w = pw(z) / (pw(z) + pw(z / ratio))
    return np.where(f < 0.5, w, 1 - w)


LOGDEN = np.log(pw(GRID))


def corrected(zs, chunk=4000):
    """Conditional MLE (bounded to [0, |Z|]) and conditional-likelihood mean, on a grid; |Z| > 12 unchanged."""
    mle_, mean_ = zs.copy(), zs.copy()
    idx = np.where(zs <= 12)[0]
    for i in range(0, len(idx), chunk):
        j = idx[i:i + chunk]
        z = zs[j][:, None]
        ll = stats.norm.logpdf(z - GRID[None, :]) - LOGDEN[None, :]
        w = np.exp(ll - ll.max(axis=1, keepdims=True))
        mean_[j] = (w * GRID).sum(1) / w.sum(1)
        ll_b = np.where(GRID[None, :] <= z, ll, -np.inf)
        mle_[j] = GRID[np.argmax(ll_b, axis=1)]
    return mle_, mean_


rows, zrows = [], []
for nca, nco in ((20000, 50000), (60620, 970216), (150000, 280000)):
    N, phi = nca + nco, nca / (nca + nco)
    for model in ("exponential", "heavy-tailed", "alpha"):
        x = np.exp(rng.uniform(np.log(0.002), np.log(0.5), args.n))
        if model == "exponential":
            mag = rng.exponential(0.04, args.n)
        elif model == "heavy-tailed":
            mag = np.abs(rng.standard_t(2, args.n)) * 0.02
        else:
            mag = np.abs(rng.normal(0, 0.012, args.n)) / np.sqrt(2 * x * (1 - x))
        b = np.clip(mag, 0, 3) * rng.choice([-1, 1], args.n)
        se = np.sqrt(V(x, np.exp(b), phi) / (2 * N))
        bh = b + rng.normal(0, se)
        z = np.abs(bh) / se
        sel = z > C
        rm = (bh > 0)[sel]
        f_risk = np.where(rm, x[sel], 1 - x[sel])
        zs, bs = z[sel], np.abs(bh[sel])
        se_t = np.sqrt(V(f_risk, np.exp(np.abs(b[sel])), phi) / (2 * N))
        z_true = np.abs(b[sel]) / se_t
        e = {"est": expected(f_risk, bs, zs, phi),
             "true": expected(f_risk, np.abs(b[sel]), z_true, phi)}
        m1, m2 = corrected(zs)
        mu = {"mle": m1, "mean": m2}
        mu["mse"] = (mu["mle"] + mu["mean"]) / 2
        for k, m in mu.items():
            s = m / zs
            e[k] = expected(f_risk, bs * s, m, phi)
            zrows.append(dict(cases=nca, model=model, estimator=k, bias=np.mean(m - z_true),
                              rmse=np.sqrt(np.mean((m - z_true) ** 2))))
        zrows.append(dict(cases=nca, model=model, estimator="none", bias=np.mean(zs - z_true),
                          rmse=np.sqrt(np.mean((zs - z_true) ** 2))))
        maf = x[sel]
        for kb in range(-1, 5):
            s = np.ones(len(maf), bool) if kb < 0 else (maf > EDG[kb]) & (maf <= EDG[kb + 1])
            if s.sum() < 50:
                continue
            rows.append(dict(cases=nca, controls=nco, model=model, bin="all" if kb < 0 else LAB[kb],
                             n=int(s.sum()), obs=rm[s].mean(),
                             **{f"exp_{k}": v[s].mean() for k, v in e.items()}))
        print("done", nca, nco, model, int(sel.sum()), flush=True)
r = pd.DataFrame(rows)
zr = pd.DataFrame(zrows)
r.to_csv(os.path.join(args.out, "v26_wc_check_bins.tsv"), sep="\t", index=False)
zr.to_csv(os.path.join(args.out, "v26_wc_check_z.tsv"), sep="\t", index=False)
pd.set_option("display.width", 220)
print((r.set_index(["cases", "model", "bin"]).drop(columns="controls")).round(3).to_string())
print(zr.round(3).to_string())
