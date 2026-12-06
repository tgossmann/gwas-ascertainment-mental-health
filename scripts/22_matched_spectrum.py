#!/usr/bin/env python3
"""Spectrum comparison matched on allele frequency and variance explained (v8).

Each lead SNP gets
  - minor : risk allele is the minor allele in the population considered
  - exp   : expected minor status without selection, given discovery power
            (18_v7_analysis.py; 0.5 for quantitative traits)
  - maf   : European minor allele frequency (discovery frequency)
  - q2    : variance explained, from the winner's-curse-corrected Z
            (conditional MLE given p < 1e-5): quantitative traits Zc^2 / N
            (N from the file, or 1/(2pq se^2) for standardised traits without N);
            case-control traits on the liability scale,
            Zc^2 / Neff * K^2 (1-K)^2 / (phi(t)^2 * 0.25), K = population prevalence.
Lead SNPs are binned jointly by MAF (5 bins) and q2 (tertiles over all lead
SNPs); every group is compared with the other diseases reweighted to the
group's distribution over the 15 cells (each disease weighted equally within a
cell). Block bootstrap over 5-Mb blocks for all sets jointly.

Groups: well-being spectrum, internalizing, schizophrenia-bipolar,
neurodevelopmental, compulsive, quantitative control (height), other diseases.

Usage : python3 22_matched_spectrum.py --base .. --out ../results_tex --fig ../figures
"""
import argparse
import os
import sys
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
ap.add_argument("--sets", default="g_sets_v8")
ap.add_argument("--annotation", default="annotation_v8_all.tsv")
ap.add_argument("--leads", default="ss_sets_v8/ss_trait_leads.tsv")
ap.add_argument("--boot", type=int, default=10000)
ap.add_argument("--thr", type=float, default=1e-5, help="lead SNPs with p below this (subsets of the 1e-5 leads)")
ap.add_argument("--tag", default="v8", help="prefix of the output files")
ap.add_argument("--block", type=float, default=5e6)
a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
B = a.base
rng = np.random.default_rng(22)

# expectation machinery of 18 (functions and study sizes only)
src = open(os.path.join(here, "18_v7_analysis.py")).read()
pre = src[:src.index("# European frequency of each set's risk allele")]
pre = pre[pre.index("# cases and controls"):]
H = {"np": np, "stats": stats}
exec(compile(pre, "18", "exec"), H)
NCC, C5, power, vterm = H["NCC"], H["C5"], H["power"], H["vterm"]
# lifetime / population prevalence (approximate; used only for the liability-scale q2)
K = {"MDD": 0.15, "ANX": 0.15, "PTSD": 0.07, "SCZ": 0.01, "BIP": 0.01, "ADHD": 0.05, "ASD": 0.012,
     "AN": 0.009, "OCD": 0.025, "CAD": 0.06, "T2D": 0.10, "IBD": 0.005, "AST": 0.10, "BRCA": 0.12,
     "RA": 0.01, "AF": 0.03, "PRCA": 0.12}

SRC8 = open(os.path.join(here, "08_trait_vs_diseases.py")).read()
SRC8 = SRC8[:SRC8.index("trt = resolve(")]
leads = pd.read_csv(os.path.join(B, a.leads), sep="\t")
GLAB = {"wellbeing_spectrum": "WB", "internalizing": "INT", "sb": "SB", "neurodevelopmental": "ND",
        "compulsive": "COMP", "quantitative": "HGT", "reference_disease": "ref"}
NAMES = {"WB": "Well-being spectrum", "INT": "Internalizing", "SB": "Schizophrenia–bipolar",
         "ND": "Neurodevelopmental", "COMP": "Compulsive", "HGT": "Height (quantitative control)",
         "ref": "Other diseases"}
POPS = [("eur", "Eur", "European"), ("afr", "Afr", "African")]


def load(pop):
    sys.argv = ["x", "--sets", os.path.join(B, a.sets), "--annotation", os.path.join(B, a.annotation),
                "--out", "/tmp", "--pop", pop]
    ns = {"__file__": os.path.join(here, "08_trait_vs_diseases.py")}
    exec(compile(SRC8, "08", "exec"), ns)
    d = pd.concat([ns["resolve"](ns["rd"](f)) for f in ("group_snps.tsv", "reference_snps.tsv")])
    d = d.drop(columns=[c for c in ("p",) if c in d]).merge(
        leads[["trait", "rsid", "p", "abs_effect", "se", "neff", "effect_scale"]], on=["trait", "rsid"], how="left")
    d["pos"] = d["pos"].astype(int)
    d["block"] = d["chr"].astype(str) + ":" + (d["pos"] // a.block).astype(int).astype(str)
    lf = d["liab_freq"]
    d["minor"] = np.where(lf.isna() | (lf <= 0) | (lf >= 1) | (lf == 0.5), np.nan, (lf < 0.5).astype(float))
    d["set"] = d["group"].map(GLAB)
    return d[d["p"] < a.thr].copy()


CTH = stats.norm.isf(a.thr / 2)


def shrink(z, c=CTH):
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


eur = load("eur")
feur = eur[["trait", "rsid", "liab_freq"]].rename(columns={"liab_freq": "f_eur"})


def annotate(d):
    d = d.merge(feur, on=["trait", "rsid"], how="left")
    f = d["f_eur"].clip(1e-4, 1 - 1e-4).to_numpy()
    p = d["p"].clip(lower=1e-300).to_numpy()
    z = stats.norm.isf(p / 2)
    s = shrink(z)
    zc = z * s
    b = d["abs_effect"].to_numpy()
    cc = (d["effect_scale"] == "logOR").to_numpy()
    # expected minor status (discovery power), observed effects as in 18
    phi = np.array([NCC[t][0] / sum(NCC[t][:2]) if t in NCC else np.nan for t in d["trait"]])
    w = np.full(len(d), 0.5)
    ok = cc & ~np.isnan(phi)
    o = np.exp(b[ok])
    ratio = np.sqrt(vterm(1 - f[ok], o, phi[ok]) / vterm(f[ok], o, phi[ok]))
    po, pa = power(z[ok], CTH), power(z[ok] / ratio, CTH)
    w[ok] = po / (po + pa)
    d["exp"] = np.where(d["liab_freq"] < 0.5, w, 1 - w)
    d["exp"] = np.where(d["minor"].isna(), np.nan, d["exp"])
    d["excess"] = d["minor"] - d["exp"]
    # same with effects and Z corrected for the winner's curse
    wc = np.full(len(d), 0.5)
    oc = np.exp(b[ok] * s[ok])
    ratio_c = np.sqrt(vterm(1 - f[ok], oc, phi[ok]) / vterm(f[ok], oc, phi[ok]))
    pc_, pac = power(zc[ok], CTH), power(zc[ok] / ratio_c, CTH)
    wc[ok] = pc_ / (pc_ + pac)
    d["exp_c"] = np.where(d["liab_freq"] < 0.5, wc, 1 - wc)
    d["exp_c"] = np.where(d["minor"].isna(), np.nan, d["exp_c"])
    d["excess_c"] = d["minor"] - d["exp_c"]
    d["abs_effect_c"] = b * s
    # variance explained
    pq2 = 2 * f * (1 - f)
    n_q = np.where(d["neff"].notna(), d["neff"], 1 / (pq2 * d["se"] ** 2))
    q2 = np.where(cc, np.nan, zc ** 2 / n_q)
    for i in np.where(ok)[0]:
        t = d["trait"].iloc[i]
        nca, nco = NCC[t][:2]
        neff = 4 / (1 / nca + 1 / nco)
        kk = K[t]
        tt = stats.norm.isf(kk)
        q2[i] = zc[i] ** 2 / neff * kk ** 2 * (1 - kk) ** 2 / (stats.norm.pdf(tt) ** 2 * 0.25)
    d["q2"] = q2
    d["maf"] = np.minimum(f, 1 - f)
    return d


MAFE = [0.05, 0.1, 0.2, 0.3]
res, cellrows = [], []
for pop, PK, plab in POPS:
    d = annotate(eur if pop == "eur" else load("afr"))
    d = d.dropna(subset=["minor", "q2", "maf"])
    qe = np.quantile(d["q2"], [1 / 3, 2 / 3])
    d["cell"] = np.digitize(d["maf"], MAFE) * 3 + np.digitize(d["q2"], qe)
    blocks = sorted(d["block"].unique())
    bi = d["block"].map({b: i for i, b in enumerate(blocks)}).to_numpy()
    d["bi"] = bi
    W = np.stack([np.bincount(r, minlength=len(blocks)) for r in
                  rng.integers(0, len(blocks), size=(a.boot, len(blocks)))]).astype(float)
    NC = 15

    def mats(x, col):
        """block x cell matrices of sums and counts"""
        S = np.zeros((len(blocks), NC))
        C = np.zeros((len(blocks), NC))
        np.add.at(S, (x["bi"].to_numpy(), x["cell"].to_numpy()), x[col].to_numpy())
        np.add.at(C, (x["bi"].to_numpy(), x["cell"].to_numpy()), 1)
        return S, C

    def ref_cells(col):
        """per-cell mean of other diseases (each disease equally), observed and bootstrap"""
        obs, boot = [], []
        for _, x in d[d["set"] == "ref"].groupby("trait"):
            S, C = mats(x, col)
            with np.errstate(invalid="ignore", divide="ignore"):
                obs.append(S.sum(0) / C.sum(0))
                boot.append((W @ S) / (W @ C))
        return np.nanmean(obs, axis=0), np.nanmean(np.stack(boot), axis=0)

    for col in ("minor", "excess", "excess_c"):
        r_obs, r_boot = ref_cells(col)
        for k in ["WB", "INT", "SB", "ND", "COMP", "HGT"]:
            x = d[d["set"] == k]
            S, C = mats(x, col)
            cnt = C.sum(0)
            wcell = cnt / cnt.sum()
            okc = ~np.isnan(r_obs)
            wcell2 = np.where(okc, wcell, 0)
            wcell2 = wcell2 / wcell2.sum()
            g_obs = np.nansum(S.sum(0)[okc]) / cnt[okc].sum()
            m_obs = np.nansum(wcell2 * np.nan_to_num(r_obs))
            gb = (W @ S[:, okc]).sum(1) / (W @ C[:, okc]).sum(1)
            mb = np.nansum(wcell2[None, :] * np.nan_to_num(r_boot), axis=1)
            dist = gb - mb
            p = min(1.0, 2 * min((dist <= 0).mean(), (dist >= 0).mean()) + 1 / a.boot)
            res.append(dict(pop=pop, stat=col, set=k, n=int(cnt[okc].sum()), group=g_obs, ref_matched=m_obs,
                            diff=g_obs - m_obs, lo=np.nanpercentile(dist, 2.5), hi=np.nanpercentile(dist, 97.5),
                            p=p, share_lost=1 - cnt[okc].sum() / cnt.sum()))
    # raw shares and expectations per set (for the table)
    for k, x in d.groupby("set"):
        cellrows.append(dict(pop=pop, set=k, n=len(x), f=x["minor"].mean(), e=x["exp"].mean(), e_c=x["exp_c"].mean(),
                             maf_med=x["maf"].median(), q2_med=x["q2"].median(),
                             maf_lt10=(x["maf"] < 0.1).mean()))
    d.to_csv(os.path.join(a.out, f"{a.tag}_matched_snps_{pop}.tsv.gz"), sep="\t", index=False)
    print("done", pop)
res = pd.DataFrame(res)
raw = pd.DataFrame(cellrows)
res.to_csv(os.path.join(a.out, f"{a.tag}_matched_spectrum.tsv"), sep="\t", index=False)
raw.to_csv(os.path.join(a.out, f"{a.tag}_set_summary.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250)
print(raw.round(5).to_string())
print(res.round(4).to_string())

if a.tag != "v8":
    sys.exit(0)
# figure: matched difference from other diseases, per group, European and African
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42})   # Arial/Helvetica >= 8 pt
fig, ax = plt.subplots(figsize=(5.6, 3.6))
order = ["HGT", "WB", "INT", "SB", "ND", "COMP"]
col = {"eur": "#191919", "afr": "#e0457b"}
mark = {"eur": "o", "afr": "s"}                      # marker as well as colour
for j, (pop, _, plab) in enumerate(POPS):
    x = res[(res["pop"] == pop) & (res["stat"] == "minor")].set_index("set").loc[order]
    ys = np.arange(len(order)) + (j - 0.5) * 0.25
    ax.hlines(ys, 100 * x["lo"], 100 * x["hi"], color=col[pop], lw=1.4)
    ax.plot(100 * x["diff"], ys, mark[pop], color=col[pop], mec="white", ms=6, label=f"{plab} frequencies")
ax.axvline(0, color="#666666", lw=0.8, ls=":")
ax.set_yticks(range(len(order)), [NAMES[k] for k in order], fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("Share of minor risk alleles minus other diseases\nmatched on allele frequency and variance explained "
              "(percentage points)", fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="upper right")
fig.tight_layout()
for e in ("pdf", "png"):
    fig.savefig(os.path.join(a.fig, f"Fig_v8_matched_spectrum.{e}"), dpi=200, bbox_inches="tight")
