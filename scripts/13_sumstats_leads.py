#!/usr/bin/env python3
"""Lead SNPs from full GWAS summary statistics.

Reads GWAS Catalog harmonised summary statistics (*.h.tsv.gz; both the
current standard column names and the older hm_* names), keeps biallelic
SNPs with an rsID, a single-base allele pair and p below --p, and clumps by
distance (lowest p first, one SNP per --window). The sign of the effect of
the effect allele comes from beta or log(odds ratio).

Input : config/sumstats.tsv with columns
          trait  group  polarity  file  [study]
        (polarity -1 for traits where a higher value is protective, e.g.
         well-being; file relative to --dir)
Output: <out>/ss_trait_leads.tsv  (one row per trait lead SNP)
        <out>/ss_group_leads.tsv  (traits of a group pooled, then clumped)
        <out>/ss_rsids.txt        (all lead rsIDs, for annotation)

Usage : python3 13_sumstats_leads.py --config ../config/sumstats.tsv \
            --dir ../sumstats --out ../ss_sets [--p 1e-5 --window 500000]
"""
import argparse
import gzip
import os
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--p", type=float, default=1e-5)
ap.add_argument("--window", type=int, default=500_000)
ap.add_argument("--chunksize", type=int, default=1_000_000)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

# column synonyms: current GWAS-SSF standard, older harmonised (hm_*), common raw names
SYN = {
    "rsid": ["rsid", "hm_rsid", "RSID", "RS", "SNP", "snp", "MarkerName", "ID", "variant_id"],
    "chr": ["chromosome", "hm_chrom", "CHR", "chr", "#CHROM", "CHROM"],
    "pos": ["base_pair_location", "hm_pos", "BP", "POS", "pos"],
    "ea": ["effect_allele", "hm_effect_allele", "EFFECT_ALLELE", "A1", "EA", "ALT"],
    "oa": ["other_allele", "hm_other_allele", "OTHER_ALLELE", "A2", "NEA", "REF"],
    "beta": ["beta", "hm_beta", "BETA", "b", "Effect", "LogOR"],
    "zcol": ["Z", "z", "zscore", "Zscore"],
    "se": ["standard_error", "SE", "se", "StdErrLogOR"],
    "neff": ["NEFF", "Neff", "neff", "effective_cases"],
    "neffhalf": ["Neff_half", "NEFFDIV2"],
    "nca": ["Nca", "NCAS", "ncases", "num_cases", "cases"],
    "nco": ["Nco", "NCON", "ncontrols", "num_controls"],
    "n": ["n", "N"],
    "or": ["odds_ratio", "hm_odds_ratio", "OR"],
    "p": ["p_value", "P", "p", "PVAL", "pval", "P-value"],
    "eaf": ["effect_allele_frequency", "hm_effect_allele_frequency", "EFFECT_ALLELE_FREQ", "FRQ", "EAF", "Freq1", "FREQ", "HRC_FRQ_A1"],
}


def pick(cols):
    out = {}
    for k, names in SYN.items():
        for n in names:
            if n in cols:
                out[k] = n
                break
    return out


def read_gwasvcf(path, skip):
    """GWAS-VCF (MRC IEU style): #CHROM POS ID REF ALT ... FORMAT sample;
    effect size ES and -log10 p LP (or P) in the sample column; effect allele ALT."""
    hits = []
    for ch in pd.read_csv(path, sep="\t", skiprows=skip, dtype=str, chunksize=args.chunksize):
        fmt = ch["FORMAT"].iloc[0].split(":")
        vals = ch[ch.columns[-1]].str.split(":", expand=True)
        vals.columns = fmt[:vals.shape[1]]
        if "LP" in vals:
            p = 10 ** -pd.to_numeric(vals["LP"], errors="coerce")
        else:
            p = pd.to_numeric(vals["P"], errors="coerce")
        d = pd.DataFrame({"rsid": ch["ID"], "chr": ch["#CHROM"], "pos": ch["POS"], "ea": ch["ALT"],
                          "oa": ch["REF"], "beta": vals["ES"], "p": p.values})
        if "AF" in vals:
            d["eaf"] = vals["AF"].values
        hits.append(d[d["p"] < args.p])
    return pd.concat(hits), {"format": "GWAS-VCF"}


def read_hits(path):
    opener = gzip.open if path.endswith(".gz") else open
    skip = 0                                    # PGC files start with ## meta lines
    with opener(path, "rt") as f:
        line = f.readline()
        while line.startswith("##"):
            skip += 1
            line = f.readline()
    sep = "\t" if "\t" in line else r"\s+"          # some files are space-separated
    cols = line.rstrip("\n").split("\t") if sep == "\t" else line.split()
    if "FORMAT" in cols and "#CHROM" in cols:
        d, c = read_gwasvcf(path, skip)
        return finish(d), c
    c = pick(cols)
    need = {"rsid", "chr", "pos", "ea", "oa", "p"}
    missing = need - set(c)
    if missing or ("beta" not in c and "or" not in c and "zcol" not in c):
        raise ValueError(f"{path}: cannot find columns {missing or 'beta/odds_ratio'}; header: {cols[:20]}")
    use = [c[k] for k in c]
    hits = []
    for ch in pd.read_csv(path, sep=sep, usecols=use, chunksize=args.chunksize, dtype=str,
                          skiprows=skip, engine="c" if sep == "\t" else "python"):
        ch = ch.rename(columns={v: k for k, v in c.items()})
        ch["p"] = pd.to_numeric(ch["p"], errors="coerce")
        ch = ch[ch["p"] < args.p]
        if len(ch):
            hits.append(ch)
    if not hits:
        return pd.DataFrame(), c
    return finish(pd.concat(hits)), c


def finish(d):
    if d.empty:
        return d
    d["ea"], d["oa"] = d["ea"].str.upper(), d["oa"].str.upper()
    d = d[d["rsid"].astype(str).str.match(r"^rs\d+$") & d["ea"].isin(list("ACGT")) & d["oa"].isin(list("ACGT"))]
    d["chr"] = d["chr"].astype(str).str.replace("chr", "", regex=False)
    d = d[d["chr"].isin([str(i) for i in range(1, 23)])].copy()
    d["pos"] = pd.to_numeric(d["pos"], errors="coerce")
    num = lambda k: pd.to_numeric(d[k], errors="coerce") if k in d else pd.Series(np.nan, index=d.index)
    if "beta" in d:
        eff = num("beta")
    elif "or" in d:
        eff = np.log(num("or"))
    else:
        eff = num("zcol")
    d["sign"] = np.sign(eff)
    # effective sample size per SNP, where given
    neff = num("neff")
    neff = neff.fillna(2 * num("neffhalf"))
    nca, nco = num("nca"), num("nco")
    neff = neff.fillna(4 / (1 / nca + 1 / nco))
    d["neff"] = neff.fillna(num("n"))
    d["eaf"] = num("eaf")
    d["se"] = num("se")
    # per-allele effect (log OR for case-control, beta for quantitative traits);
    # files with Z only: effect = Z * se, se approximated as 2 / sqrt(Neff * 2pq)
    if "beta" in d or "or" in d:
        d["effect"] = eff
    else:
        f = d["eaf"].clip(0.01, 0.99)
        d["effect"] = eff * 2 / np.sqrt(d["neff"] * 2 * f * (1 - f))
    d = d[d["pos"].notna() & (d["sign"] != 0) & d["sign"].notna()]
    return d


def clump(d):
    keep, taken = [], {}
    for i, r in d.sort_values("p").iterrows():
        lst = taken.setdefault(r["chr"], [])
        if all(abs(r["pos"] - q) > args.window for q in lst):
            lst.append(r["pos"])
            keep.append(i)
    return d.loc[keep]


cfg = pd.read_csv(args.config, sep="\t", comment="#")
rows, log = [], []
for r in cfg.itertuples():
    path = os.path.join(args.dir, r.file)
    if not os.path.exists(path):
        print(f"MISSING {r.trait}: {path}")
        log.append(dict(trait=r.trait, status="missing file"))
        continue
    cache = os.path.join(args.out, "traits", f"{r.trait}.tsv")
    cached = None
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(path):
        cached = pd.read_csv(cache, sep="\t", dtype={"chr": str})
        if "abs_effect" not in cached:              # cache from an older version
            cached = None
    if cached is not None:
        lead = cached
        rows.append(lead)
        log.append(dict(trait=r.trait, status="ok (cached)", n_leads=len(lead)))
        print(f"{r.trait}: {len(lead):,} lead SNPs (cached)")
        continue
    try:
        d, c = read_hits(path)
    except ValueError as e:
        print(f"SKIPPED {r.trait}: {e}")
        log.append(dict(trait=r.trait, status=f"skipped: {e}"))
        continue
    if d.empty:
        log.append(dict(trait=r.trait, status="no SNPs below threshold"))
        continue
    d = d.drop_duplicates("rsid")
    lead = clump(d)
    # risk allele: the allele whose effect points in the risk direction
    risk_is_ea = (lead["sign"] * r.polarity) > 0
    lead = lead.assign(trait=r.trait, group=r.group,
                       risk=np.where(risk_is_ea, lead["ea"], lead["oa"]),
                       nonrisk=np.where(risk_is_ea, lead["oa"], lead["ea"]))
    lead = lead.assign(abs_effect=lead["effect"].abs(), se=lead["se"], neff=lead["neff"],
                       effect_scale=getattr(r, "scale", "logOR"))
    lead = lead[["trait", "group", "rsid", "chr", "pos", "p", "risk", "nonrisk", "abs_effect", "se", "neff",
                 "effect_scale"]]
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    lead.to_csv(cache, sep="\t", index=False)
    rows.append(lead)
    log.append(dict(trait=r.trait, status="ok", n_below_p=len(d), n_leads=len(lead),
                    columns=";".join(f"{k}={v}" for k, v in c.items())))
    print(f"{r.trait}: {len(d):,} SNPs with p < {args.p:g}, {len(lead):,} lead SNPs")

trait = pd.concat(rows)
trait.to_csv(os.path.join(args.out, "ss_trait_leads.tsv"), sep="\t", index=False)
grp = pd.concat([clump(trait[trait["group"] == g]) for g in trait["group"].unique()])
grp.to_csv(os.path.join(args.out, "ss_group_leads.tsv"), sep="\t", index=False)
with open(os.path.join(args.out, "ss_rsids.txt"), "w") as f:
    f.write("\n".join(sorted(set(trait["rsid"]))) + "\n")
pd.DataFrame(log).to_csv(os.path.join(args.out, "ss_build_log.tsv"), sep="\t", index=False)
print(grp.groupby("group").size().to_string())
