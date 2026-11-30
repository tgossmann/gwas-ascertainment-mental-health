#!/usr/bin/env python3
"""Print every number quoted in the manuscript Results, from the result folders
(main = g_results_flip; sensitivity: exclude, flip_afr, flip_w100000)."""
import sys, pandas as pd
base = sys.argv[1] if len(sys.argv) > 1 else ".."
pd.set_option("display.width", 220)
for v in ["flip", "exclude", "flip_afr", "flip_w100000"]:
    d = f"{base}/g_results_{v}"
    g = pd.read_csv(f"{d}/group_summary.tsv", sep="\t")
    t = pd.read_csv(f"{d}/group_tests.tsv", sep="\t")
    print(f"\n===== {v}")
    print(g[["set", "n", "f_minor", "f_minor_lo", "f_minor_hi", "null_f_minor", "null_f_minor_lo",
             "null_f_minor_hi", "p_minor_vs_matched", "f_derived", "f_derived_lo", "f_derived_hi",
             "null_f_derived", "p_derived_vs_matched", "f_minor_pct_among_ref_traits",
             "share_shared_locus"]].round(3).to_string(index=False))
    print(t[["subset", "outcome", "test", "n", "df", "p"]].round(3).to_string(index=False))
    if v == "flip":
        print(pd.read_csv(f"{d}/trait_summary.tsv", sep="\t")[["set", "group", "n", "f_minor", "f_minor_lo",
              "f_minor_hi", "p_minor_vs_matched", "f_derived", "p_derived_vs_matched"]].round(3).to_string(index=False))
        print(pd.read_csv(f"{d}/shared_loci.tsv", sep="\t").round(3).to_string(index=False))
        r = pd.read_csv(f"{d}/reference_traits_summary.tsv", sep="\t")
        print("reference traits", len(r), "SNPs", r.n.sum(), "f_minor median/IQR", r.f_minor.median().round(3),
              r.f_minor.quantile([.25, .75]).round(3).tolist(), "f_derived median/IQR", r.f_derived.median().round(3),
              r.f_derived.quantile([.25, .75]).round(3).tolist())
        pc = pd.read_csv(f"{d}/profile_coarse.tsv", sep="\t")
        print(pc[pc.set.isin(["wellbeing_spectrum", "internalizing", "sb", "reference_disease"])].round(3).to_string(index=False))
        dt = pd.read_csv(f"{d}/daf_tests.tsv", sep="\t")
        print(dt[dt.b == "reference_disease"].round(4).to_string(index=False))
