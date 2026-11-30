#!/usr/bin/env python3
"""Turn the summary-statistics lead SNPs (13_sumstats_leads.py) into SNP sets
in the format of 01_build_sets.py, so that 07/09/12 run on them unchanged.

Step 1 (--step rsids): list the lead rsIDs that still need an Ensembl
        annotation or a GRCh38 position  ->  <ss>/ss_rsids_new.txt
Step 2 (--step positions): after 02d has run, list GRCh38 positions of the
        lead SNPs without flanking bases  ->  <ss>/ss_positions_new.tsv (for 02c)
Step 3 (--step build): write <out>/group_snps.tsv, reference_snps.tsv,
        trait_snps.tsv and harmonised_all.tsv with GRCh38 positions; groups
        are pooled and clumped again on GRCh38 (files differ in build).

Usage : python3 14_prepare_ss.py --step rsids     --ss ../ss_sets --base ..
        python3 14_prepare_ss.py --step positions --ss ../ss_sets --base ..
        python3 14_prepare_ss.py --step build     --ss ../ss_sets --base .. --out ../g_sets_ss
"""
import argparse
import os
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--step", choices=["rsids", "positions", "build"], required=True)
ap.add_argument("--ss", required=True)
ap.add_argument("--base", default="..")
ap.add_argument("--out", default=None)
ap.add_argument("--window", type=int, default=500_000)
ap.add_argument("--extra-annotation", default=None,
                help="further annotation from 02d (e.g. ../ss_annotation_quant.tsv)")
args = ap.parse_args()
B = args.base

lead = pd.read_csv(os.path.join(args.ss, "ss_trait_leads.tsv"), sep="\t", dtype={"chr": str})
old = pd.read_csv(os.path.join(B, "annotation_allpops.tsv"), sep="\t", dtype=str)
pos_old = pd.read_csv(os.path.join(B, "lead_positions.tsv"), sep="\t", dtype=str)
new_ann = os.path.join(B, "ss_annotation.tsv")


def annotation():
    """Old annotation (catalog lead SNPs, positions from lead_positions.tsv) plus
    the new one from 02d (with chr38/pos38)."""
    a = old.merge(pos_old.rename(columns={"chr": "chr38", "pos": "pos38"}), on="rsid", how="left")
    if os.path.exists(new_ann):
        n = pd.read_csv(new_ann, sep="\t", dtype=str)
        a = pd.concat([n, a[~a["rsid"].isin(n["rsid"])]], ignore_index=True)
    if args.extra_annotation:
        n = pd.read_csv(args.extra_annotation, sep="\t", dtype=str)
        a = pd.concat([n, a[~a["rsid"].isin(n["rsid"])]], ignore_index=True)
    return a


if args.step == "rsids":
    a = annotation()
    have = set(a.loc[a["pos38"].notna(), "rsid"])
    need = sorted(set(lead["rsid"]) - have)
    with open(os.path.join(args.ss, "ss_rsids_new.txt"), "w") as f:
        f.write("\n".join(need) + "\n")
    print(f"{lead['rsid'].nunique():,} lead rsIDs, {len(need):,} need annotation -> ss_rsids_new.txt")

elif args.step == "positions":
    a = annotation()
    fl = set(pd.read_csv(os.path.join(B, "flanks.tsv"), sep="\t", dtype=str)["rsid"])
    x = a[a["rsid"].isin(set(lead["rsid"])) & ~a["rsid"].isin(fl) & a["pos38"].notna() & (a["pos38"] != "")]
    x = x[["rsid", "chr38", "pos38"]].rename(columns={"chr38": "chr", "pos38": "pos"}).drop_duplicates("rsid")
    x["pos"] = x["pos"].astype(float).astype(int)
    x.to_csv(os.path.join(args.ss, "ss_positions_new.tsv"), sep="\t", index=False)
    print(f"{len(x):,} lead SNPs need flanking bases -> ss_positions_new.tsv")

else:
    out = args.out or os.path.join(B, "g_sets_ss")
    os.makedirs(out, exist_ok=True)
    a = annotation()[["rsid", "chr38", "pos38"]].dropna().drop_duplicates("rsid")
    a = a[(a["chr38"] != "") & (a["pos38"] != "")]
    d = lead.drop(columns=["chr", "pos"]).merge(a, on="rsid", how="inner")
    d = d.rename(columns={"chr38": "chr", "pos38": "pos"})
    d["pos"] = d["pos"].astype(float).astype(int)
    d["chr"] = d["chr"].astype(str)
    d = d.assign(allele=d["risk"], liab_is_reported=True)
    print(f"{len(d):,} of {len(lead):,} trait lead SNPs with a GRCh38 position")

    def clump(x):
        keep, taken = [], {}
        for i, r in x.sort_values("p").iterrows():
            lst = taken.setdefault(r["chr"], [])
            if all(abs(r["pos"] - q) > args.window for q in lst):
                lst.append(r["pos"])
                keep.append(i)
        return x.loc[keep]

    cols = ["trait", "group", "rsid", "chr", "pos", "p", "allele", "liab_is_reported"]
    psych = d[d["group"] != "reference_disease"]
    grp = pd.concat([clump(psych[psych["group"] == g]) for g in psych["group"].unique()])
    ref = pd.concat([clump(d[(d["group"] == "reference_disease") & (d["trait"] == t)])
                     for t in d.loc[d["group"] == "reference_disease", "trait"].unique()])
    grp[cols].to_csv(os.path.join(out, "group_snps.tsv"), sep="\t", index=False)
    ref[cols].to_csv(os.path.join(out, "reference_snps.tsv"), sep="\t", index=False)
    psych[cols].to_csv(os.path.join(out, "trait_snps.tsv"), sep="\t", index=False)
    psych[cols].to_csv(os.path.join(out, "harmonised_all.tsv"), sep="\t", index=False)  # for shared-locus flags
    print(grp.groupby("group").size().to_string())
    print(f"reference: {len(ref):,} lead SNPs from {ref['trait'].nunique()} diseases")
