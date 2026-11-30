#!/usr/bin/env python3
"""Build direction-harmonised, pruned SNP sets from the GWAS Catalog.

Every association is reduced to its *liability allele*: the allele that moves
the phenotype towards the negative end of the mental-health spectrum (raises
disorder risk, neuroticism or depressive symptoms; lowers well-being).

Input : GWAS Catalog 'All associations' TSV + config/traits.tsv
Output (in --out):
  harmonised_all.tsv     every genome-wide significant, direction-resolved
                         association of the focal traits, before pruning
                         (used for the shared-locus checks)
  trait_snps.tsv         one SNP per locus per trait
  group_snps.tsv         one SNP per locus per trait group (traits of a group
                         pooled, so a locus counts once per group; 'trait' is
                         the trait of the lowest-p association at that SNP)
  reference_snps.tsv     other binary (OR-reported) disease traits, same
                         processing: empirical / frequency-matched null
  rsids.txt              all rsIDs to annotate (input to 02_fetch_ensembl.py)
  study_qc.tsv           per study: direction concordance with other studies of
                         the same trait at shared SNPs; inverted studies are
                         excluded (or flipped with --flip-inverted)
  build_log.tsv          SNP counts per filtering step

Usage : python3 01_build_sets.py --catalog gwas_catalog_associations.tsv \
            --traits ../config/traits.tsv --out ../sets
"""
import argparse
import os
import re
import pandas as pd
from common import effect_sign, is_binary, parse_risk_allele, prune_by_distance, GWAS_P

ap = argparse.ArgumentParser()
ap.add_argument("--catalog", required=True)
ap.add_argument("--traits", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--window", type=int, default=500_000)
ap.add_argument("--min-ref-snps", type=int, default=30,
                help="min pruned SNPs for a reference trait to be kept")
ap.add_argument("--qc-inverted", type=float, default=0.2,
                help="study is direction-inverted if its concordance with other studies "
                     "of the same trait at shared SNPs is <= this value")
ap.add_argument("--qc-min-comparisons", type=int, default=5)
ap.add_argument("--flip-inverted", action="store_true",
                help="flip inverted studies instead of excluding them")
ap.add_argument("--flip-studies", default="",
                help="comma-separated study accessions; with --flip-inverted, only these "
                     "inverted studies are flipped and all other inverted studies excluded")
args = ap.parse_args()
FLIP_ONLY = set(x for x in args.flip_studies.split(",") if x)


def do_flip(study):
    return args.flip_inverted and (not FLIP_ONLY or study in FLIP_ONLY)


os.makedirs(args.out, exist_ok=True)

usecols = ["SNPS", "STRONGEST SNP-RISK ALLELE", "P-VALUE", "OR or BETA",
           "95% CI (TEXT)", "MAPPED_TRAIT", "MAPPED_TRAIT_URI", "CHR_ID",
           "CHR_POS", "STUDY ACCESSION", "INITIAL SAMPLE SIZE"]
cat = pd.read_csv(args.catalog, sep="\t", usecols=lambda c: c in usecols,
                  dtype=str, low_memory=False)
log = [("catalog rows", "all", len(cat))]

cat["p"] = pd.to_numeric(cat["P-VALUE"], errors="coerce")
cat = cat[cat["p"] < GWAS_P]
log.append(("p < 5e-8", "all", len(cat)))

parsed = cat["STRONGEST SNP-RISK ALLELE"].map(parse_risk_allele)
cat["rsid"] = [a for a, _ in parsed]
cat["allele"] = [b for _, b in parsed]
cat = cat[cat["rsid"].notna()]
log.append(("single rsID with A/C/G/T reported allele", "all", len(cat)))

cat["chr"] = cat["CHR_ID"]
cat["pos"] = pd.to_numeric(cat["CHR_POS"], errors="coerce")
cat = cat[cat["chr"].isin([str(i) for i in range(1, 23)]) & cat["pos"].notna()]
log.append(("autosomal with GRCh38 position", "all", len(cat)))

cat["sign"] = [effect_sign(o, c) for o, c in zip(cat["OR or BETA"], cat["95% CI (TEXT)"])]
cat["binary"] = [is_binary(o, c) for o, c in zip(cat["OR or BETA"], cat["95% CI (TEXT)"])]
cat["trait_lc"] = cat["MAPPED_TRAIT"].str.strip().str.lower()

traits = pd.read_csv(args.traits, sep="\t", dtype={"fecundity_ratio": float})


def resolve_direction(rows, polarity):
    """Keep associations with a known effect sign and mark whether the
    reported allele is the liability allele."""
    rows = rows[rows["sign"] != 0].copy()
    rows["liab_is_reported"] = (rows["sign"] * polarity) > 0
    # key that identifies the liability allele without needing the allele pair
    rows["liab_key"] = rows["allele"].where(rows["liab_is_reported"], "not:" + rows["allele"])
    return rows


def collapse(rows):
    """One row per SNP (lowest p); drop SNPs whose associations disagree on
    the liability allele. (Opposite-strand reports of the same allele would be
    dropped too; their number is small and logged.)"""
    if rows.empty:
        return rows, 0

    def consistent(keys):
        pos = {k for k in keys if not k.startswith("not:")}
        neg = {k[4:] for k in keys if k.startswith("not:")}
        if len(pos) > 1 or (pos & neg):
            return False          # two different liability alleles, or X vs not-X
        if not pos and len(neg) > 1:
            return False          # 'not A' and 'not G': impossible for a biallelic SNP
        return True               # e.g. 'G' and 'not A' agree for an A/G SNP

    ok = rows.groupby("rsid")["liab_key"].agg(lambda s: consistent(set(s)))
    n_conflict = int((~ok).sum())
    rows = rows[rows["rsid"].map(ok)].sort_values("p").drop_duplicates("rsid")
    return rows, n_conflict


harm = []
for t in traits.itertuples():
    rx = re.compile(t.trait_regex)
    rows = cat[cat["trait_lc"].map(lambda s: bool(rx.search(s)) if isinstance(s, str) else False)]
    n0 = rows["rsid"].nunique()
    labels = "; ".join(sorted(rows["trait_lc"].unique()))[:300]
    r = resolve_direction(rows, t.polarity).assign(
        trait=t.trait, group=t.group, qc_order=t.qc_order,
        polarity=t.polarity, fecundity_ratio=t.fecundity_ratio)
    harm.append(r)
    log += [(f"{t.trait}: unique SNPs (matched labels: {labels})", t.trait, n0),
            (f"{t.trait}: SNPs with effect direction", t.trait, r["rsid"].nunique())]

harm = pd.concat(harm)


# --- study-level direction QC ----------------------------------------------
def agree(k1, k2):
    """Do two liability keys agree for a biallelic SNP? None = undecidable."""
    p1, p2 = not k1.startswith("not:"), not k2.startswith("not:")
    a1, a2 = k1.replace("not:", ""), k2.replace("not:", "")
    if p1 and p2:
        return a1 == a2
    if not p1 and not p2:
        return True if a1 == a2 else None
    return a1 != a2


qc = []
for tr, g in harm.groupby("trait"):
    for st, gs in g.groupby("STUDY ACCESSION"):
        oth = g[(g["STUDY ACCESSION"] != st) & g["rsid"].isin(gs["rsid"])]
        m = gs[["rsid", "liab_key"]].merge(oth[["rsid", "liab_key"]], on="rsid")
        r = [x for x in (agree(a, b) for a, b in zip(m["liab_key_x"], m["liab_key_y"])) if x is not None]
        qc.append({"trait": tr, "study": st, "n_assoc": len(gs), "n_comparisons": len(r),
                   "concordance": sum(r) / len(r) if r else float("nan")})
qc = pd.DataFrame(qc)
qc["action"] = "keep"
inv = (qc["n_comparisons"] >= args.qc_min_comparisons) & (qc["concordance"] <= args.qc_inverted)
qc.loc[inv, "action"] = ["flip" if do_flip(x) else "exclude" for x in qc.loc[inv, "study"]]
qc.to_csv(os.path.join(args.out, "study_qc.tsv"), sep="\t", index=False)
for r in qc[inv].itertuples():
    sel = (harm["trait"] == r.trait) & (harm["STUDY ACCESSION"] == r.study)
    if do_flip(r.study):
        harm.loc[sel, "liab_is_reported"] = ~harm.loc[sel, "liab_is_reported"]
        harm.loc[sel, "liab_key"] = harm.loc[sel, "allele"].where(harm.loc[sel, "liab_is_reported"],
                                                                 "not:" + harm.loc[sel, "allele"])
    else:
        harm = harm[~sel]
    log.append((f"{r.trait}: study {r.study} direction-inverted vs other studies "
                f"({r.concordance:.2f} of {r.n_comparisons}) -> {r.action}", r.trait, r.n_assoc))

# --- cross-trait QC between genetically related traits ----------------------
# Traits with qc_order 0 (odds-ratio-based disorders) are the anchor. Studies of
# traits with qc_order 1 are checked against the anchor of the same direction
# family (internalizing disorders), traits with qc_order 2 against the anchor
# plus the already-checked qc_order-1 traits. A study that the within-trait
# check cannot catch (because it IS the majority of its trait) is caught here.
cross = []
anchor = harm[harm["group"] == "internalizing"]
for level in (1, 2):
    anc = anchor.sort_values("p").drop_duplicates("rsid")[["rsid", "liab_key"]]
    against = "+".join(sorted(anchor["trait"].unique()))
    for (tr, st), gs in harm[harm["qc_order"] == level].groupby(["trait", "STUDY ACCESSION"]):
        m = gs[["rsid", "liab_key"]].merge(anc, on="rsid")
        r = [x for x in (agree(a, b) for a, b in zip(m["liab_key_x"], m["liab_key_y"])) if x is not None]
        conc = sum(r) / len(r) if r else float("nan")
        act = "keep"
        if len(r) >= args.qc_min_comparisons and conc <= args.qc_inverted:
            act = "flip" if do_flip(st) else "exclude"
            sel = (harm["trait"] == tr) & (harm["STUDY ACCESSION"] == st)
            if do_flip(st):
                harm.loc[sel, "liab_is_reported"] = ~harm.loc[sel, "liab_is_reported"]
                harm.loc[sel, "liab_key"] = harm.loc[sel, "allele"].where(
                    harm.loc[sel, "liab_is_reported"], "not:" + harm.loc[sel, "allele"])
            else:
                harm = harm[~sel]
            log.append((f"{tr}: study {st} inverted vs {against} ({conc:.2f} of {len(r)}) -> {act}",
                        tr, len(gs)))
        cross.append({"trait": tr, "study": st, "checked_against": against, "n_assoc": len(gs),
                      "n_comparisons": len(r), "concordance": conc, "action": act})
    anchor = pd.concat([anchor, harm[harm["qc_order"] == level]])
pd.DataFrame(cross).to_csv(os.path.join(args.out, "study_qc_cross_trait.tsv"), sep="\t", index=False)

# per-trait sets, after QC
per_trait = []
for t in traits.itertuples():
    c, n_conf = collapse(harm[harm["trait"] == t.trait])
    pr = prune_by_distance(c, args.window)
    per_trait.append(pr)
    log += [(f"{t.trait}: SNPs dropped, conflicting direction (after study QC)", t.trait, n_conf),
            (f"{t.trait}: one SNP per {args.window // 1000} kb (after study QC)", t.trait, len(pr))]

keep = ["trait", "group", "qc_order", "polarity", "fecundity_ratio", "rsid",
        "chr", "pos", "allele", "liab_is_reported", "liab_key", "p", "OR or BETA",
        "95% CI (TEXT)", "MAPPED_TRAIT", "STUDY ACCESSION", "INITIAL SAMPLE SIZE"]
harm[keep].to_csv(os.path.join(args.out, "harmonised_all.tsv"), sep="\t", index=False)
pd.concat(per_trait)[keep].to_csv(os.path.join(args.out, "trait_snps.tsv"), sep="\t", index=False)

# group-level sets: pool traits of one group, one SNP per locus
grp_sets = []
for grp, rows in harm.groupby("group"):
    c, n_conf = collapse(rows)
    pr = prune_by_distance(c, args.window)
    grp_sets.append(pr)
    log += [(f"group {grp}: SNPs dropped, conflicting direction across traits", grp, n_conf),
            (f"group {grp}: one SNP per locus", grp, len(pr))]
pd.concat(grp_sets)[keep].to_csv(os.path.join(args.out, "group_snps.tsv"), sep="\t", index=False)

# --- empirical null: other binary disease traits, same processing ----------
focal_ids = set(harm["rsid"])
ref = cat[cat["binary"] & ~cat["rsid"].isin(focal_ids)]
ref_out = []
for trait, rows in ref.groupby("trait_lc"):
    if "," in trait:      # skip multi-trait mappings
        continue
    c, _ = collapse(resolve_direction(rows, 1))
    if len(c) < args.min_ref_snps:
        continue
    pr = prune_by_distance(c, args.window)
    if len(pr) >= args.min_ref_snps:
        ref_out.append(pr.assign(trait=trait))
reference = pd.concat(ref_out) if ref_out else pd.DataFrame(columns=keep)
reference = reference.assign(group="reference_disease", qc_order=float("nan"),
                             polarity=1, fecundity_ratio=float("nan"))
reference[keep].to_csv(os.path.join(args.out, "reference_snps.tsv"), sep="\t", index=False)
log.append(("reference disease traits kept", "reference", reference["trait"].nunique()))
log.append(("reference SNPs (pruned)", "reference", len(reference)))

ids = sorted(set(harm["rsid"]) | set(reference["rsid"]))
with open(os.path.join(args.out, "rsids.txt"), "w") as f:
    f.write("\n".join(ids) + "\n")
pd.DataFrame(log, columns=["step", "trait", "n"]).to_csv(
    os.path.join(args.out, "build_log.tsv"), sep="\t", index=False)
print(f"focal associations: {len(harm)}  reference traits: {reference['trait'].nunique()}  "
      f"rsIDs to annotate: {len(ids)}")
