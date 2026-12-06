#!/bin/bash
# Reproduces all tables, figures and numbers of the manuscript from the
# lead-SNP sets and allele annotations included in this repository
# (no internet needed; about 5 minutes on a laptop).
# Outputs: results_tex/ (LaTeX tables and number macros), figures/ (PDF/PNG),
# g_results_*/ (intermediate results).
# Usage: bash run_analysis.sh
set -euo pipefail
cd "$(dirname "$0")/scripts"
mkdir -p ../results_tex ../figures
POPS="eur afr amr eas sas"
sfx() { [ "$1" = eur ] && echo "" || echo "_$1"; }

echo "== 1/4 GWAS Catalog analysis (Supplementary Note 2)"
for s in flip exclude; do
  mkdir -p ../g_results_$s
  python3 03_analyse.py --sets ../g_sets_$s --annotation ../annotation.tsv --out ../g_results_$s
done
mkdir -p ../g_results_flip_w100000
python3 03_analyse.py --sets ../g_sets_flip_w100000 --annotation ../annotation.tsv \
    --out ../g_results_flip_w100000 --window 100000
mkdir -p ../g_results_flip_afr
python3 03_analyse.py --sets ../g_sets_flip --annotation ../annotation_allpops.tsv \
    --out ../g_results_flip_afr --pop afr
for pop in $POPS; do
  d=../g_results_flip$(sfx $pop); mkdir -p $d
  python3 07_joint_state.py      --sets ../g_sets_flip --annotation ../annotation_allpops.tsv --out $d --pop $pop
  python3 08_trait_vs_diseases.py --sets ../g_sets_flip --annotation ../annotation_allpops.tsv --out $d --pop $pop
  python3 09_fisher_2x2.py       --sets ../g_sets_flip --annotation ../annotation_allpops.tsv --out $d --pop $pop
  python3 12_cpg.py --sets ../g_sets_flip --annotation ../annotation_allpops.tsv --flanks ../flanks.tsv --out $d --pop $pop
done
python3 11_upset.py --sets ../g_sets_flip --out ../figures
python3 10_figures_or.py --base .. --out ../figures
python3 06_make_tex.py --base .. --out ../results_tex

echo "== 2/4 summary-statistics lead SNPs: joint allele state and effect bins"
for pop in $POPS; do
  d=../g_results_ss$(sfx $pop); mkdir -p $d
  python3 07_joint_state.py --sets ../g_sets_ss --annotation ../annotation_ss_all.tsv --out $d --pop $pop
  python3 09_fisher_2x2.py  --sets ../g_sets_ss --annotation ../annotation_ss_all.tsv --out $d --pop $pop
  python3 15_effect_matched.py --sets ../g_sets_ss --annotation ../annotation_ss_all.tsv \
      --leads ../ss_sets/ss_trait_leads.tsv --out $d --pop $pop
done
python3 11_upset.py --sets ../g_sets_ss --out ../figures --name Fig1_ss_shared_loci --table shared_loci_upset_ss.tsv
python3 16_ss_summary.py --base .. --out ../results_tex --fig ../figures

echo "== 3/4 main analyses"
python3 17_v6_analysis.py --base .. --out ../results_tex --fig ../figures      # Fig. 1, share of minor risk alleles
python3 18_v7_analysis.py --base .. --out ../results_tex --fig ../figures      # expectation, Fig. 2, regression
python3 19_sim_ascertainment.py --out ../results_tex                           # simulations (Suppl. Table 2)
python3 19b_sim_ascertainment_bins.py --out ../results_tex                     # simulations by frequency bin
python3 21_checks_selection.py --base .. --out ../results_tex --fig ../figures  # largest effects, fecundity
python3 22_matched_spectrum.py --base .. --out ../results_tex --fig ../figures  # matched comparison, Fig. 3
python3 22_matched_spectrum.py --base .. --out ../results_tex --fig ../figures --thr 1e-6 --tag v11t6
python3 22_matched_spectrum.py --base .. --out ../results_tex --fig ../figures --thr 5e-8 --tag v11t8
python3 23_v8_tables.py --base .. --out ../results_tex
python3 24_rare_check.py --out ../results_tex                                  # low-frequency lead SNPs (Suppl. Table 5)
python3 25_check_wc_estimators.py --out ../results_tex                         # winner's-curse estimator check (simulation)
python3 25b_wc_check_table.py --out ../results_tex                             # Suppl. Table 4
python3 26_fig_lowfreq.py                                                       # Fig. 2
python3 27_lowfreq_sensitivity.py --out ../results_tex --fig ../figures        # Suppl. Fig. 2

echo "== 4/4 optional: effect directions of the well-being files (needs the downloaded summary statistics)"
if ls ../sumstats/*_Baselmans2019.h.tsv.gz >/dev/null 2>&1; then
  (cd .. && for t in LS PA NEU DEPS; do python3 scripts/20_direction_check.py $t; done)
else
  echo "   skipped (run the download step first, see README)"
fi
echo "== done: results_tex/ and figures/"
