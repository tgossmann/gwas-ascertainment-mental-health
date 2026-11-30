"""Shared helpers for the popgen_mental pipeline.

Core idea: every GWAS hit is reduced to a *liability allele* -- the allele that
increases disorder risk (or lowers well-being). Two direction-aware statistics
are then computed per trait:

  f_minor   = share of liability alleles that are the minor allele in Europeans
  f_derived = share of liability alleles that are the derived allele (Ensembl AA)

GWAS discovery power depends on allele frequency and |effect|, not on which
allele carries the effect, so without any link between fitness and the trait
both shares are expected to be 0.5. Negative selection against liability pushes
liability alleles to low frequency (f_minor > 0.5) and, as new mutations, to
the derived state; ancestral-susceptibility scenarios predict f_derived < 0.5.
"""
import re
import numpy as np
import pandas as pd

GWAS_P = 5e-8
NUC = set("ACGT")


def effect_sign(or_beta, ci_text):
    """Sign of the reported allele's effect on the reported trait.

    GWAS Catalog convention: BETA is stored as an absolute value and the
    direction is given in '95% CI (TEXT)' ('increase' / 'decrease'); ORs are
    stored as reported (OR<1 = protective reported allele).
    Returns +1, -1 or 0 (unknown).
    """
    t = str(ci_text).lower() if pd.notna(ci_text) else ""
    if "decrease" in t:
        return -1
    if "increase" in t:
        return 1
    try:
        v = float(or_beta)
    except (TypeError, ValueError):
        return 0
    if not np.isfinite(v) or v <= 0:
        return 0
    if "unit" in t or "sd" in t or "z score" in t or "z-score" in t:
        return 0  # beta without direction word: unknown
    # treat as odds ratio
    if v > 1:
        return 1
    if v < 1:
        return -1
    return 0


def is_binary(or_beta, ci_text):
    """Heuristic: association reported as an odds ratio (case-control trait)."""
    t = str(ci_text).lower() if pd.notna(ci_text) else ""
    if any(w in t for w in ("unit", "increase", "decrease", "sd", "z score", "z-score")):
        return False
    try:
        v = float(or_beta)
    except (TypeError, ValueError):
        return False
    return np.isfinite(v) and v > 0


def parse_risk_allele(s):
    """'rs123-A' -> ('rs123', 'A'); anything else -> (None, None)."""
    if pd.isna(s):
        return None, None
    m = re.match(r"^(rs\d+)-([ACGT])$", str(s).strip())
    return (m.group(1), m.group(2)) if m else (None, None)


def prune_by_distance(df, window=500_000):
    """Greedy clumping without LD panel: keep the lowest-p SNP, drop all SNPs
    within +/- window on the same chromosome, repeat (one SNP per locus)."""
    keep = []
    for chrom, g in df.sort_values("p").groupby("chr", sort=False):
        taken = []
        for idx, pos in zip(g.index, g["pos"]):
            if all(abs(pos - q) > window for q in taken):
                taken.append(pos)
                keep.append(idx)
    return df.loc[keep]


def bootstrap_share(x, n_boot=2000, seed=42):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return x.mean(), np.quantile(b, 0.025), np.quantile(b, 0.975)
