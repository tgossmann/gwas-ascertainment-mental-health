# gwas-ascertainment-mental-health

Code and data for

> Zarandooz S, Chen Y-C, Chollier M, Gossmann TI. **Discovery bias and an
> excess of low-frequency risk alleles in psychiatric genetic association studies.**
> (submitted)

The analysis asks whether risk alleles at GWAS lead SNPs are more often the
minor allele (as expected if purifying selection keeps them rare) for the
well-being spectrum, four genomic factors of psychiatric disorders
(internalizing, schizophrenia–bipolar, neurodevelopmental, compulsive), eight
other diseases and height, using allele frequencies of five 1000 Genomes
populations. It derives, for every lead SNP, the share of minor risk alleles
expected **without selection** from GWAS discovery power, corrects effects for
the winner's curse (mean of the conditional likelihood), compares groups
matched on allele frequency and variance explained, and tests low-frequency
lead SNPs (minor allele frequency < 5%) with traits as the unit of
replication.

## Quick start: reproduce all results (no internet, ~5 min)

```bash
pip install -r requirements.txt     # Python >= 3.10
bash run_analysis.sh
```

This regenerates every table, number and figure of the manuscript and
Supplementary Information in `results_tex/` and `figures/` from the lead-SNP
sets and allele annotations included here. The outputs as used in the paper
are included in the repository; a fresh run reproduces them exactly (all
random seeds are fixed).

## Where each result comes from

| Manuscript item | Output file | Script |
|---|---|---|
| Table 1 (lead SNPs per trait) | `results_tex/table_v8_traits.tex` | `23_v8_tables.py` |
| Table 2 (share by allele frequency) | `table_v8_mafbins.tex` | `23_v8_tables.py` |
| Fig. 1 (naive share of minor risk alleles) | `figures/Fig2_v6_minor_share.pdf` | `17_v6_analysis.py` |
| Fig. 2 (low-frequency lead SNPs) | `figures/Fig_v26_lowfreq.pdf` | `24_rare_check.py` → `26_fig_lowfreq.py` |
| Fig. 3 (share by effect size) | `figures/Fig3_v7_effect_bins.pdf` | `18_v7_analysis.py` |
| Fig. 4 (matched comparison) | `figures/Fig_v8_matched_spectrum.pdf` | `22_matched_spectrum.py` |
| Suppl. Table 1 (GWAS used) | `table_v8_meta.tex` | `23_v8_tables.py` |
| Suppl. Tables 2–3 (simulations) | `table_v7_simasc.tex`, `table_v11_simbins.tex` | `19_sim_ascertainment.py`, `19b_sim_ascertainment_bins.py` |
| Suppl. Table 4 (winner's-curse estimator check) | `table_v26_wccheck.tex` | `25_check_wc_estimators.py` → `25b_wc_check_table.py` |
| Suppl. Table 5 (low-frequency lead SNPs) | `table_v26_lowfreq.tex` | `24_rare_check.py` |
| Suppl. Table 6 (largest effects) | `table_v8_topq.tex` | `21_checks_selection.py` → `23_v8_tables.py` |
| Suppl. Tables 7–8 (matched comparison, three thresholds) | `table_v8_matched.tex`, `table_v11_thresholds.tex` | `22_matched_spectrum.py` → `23_v8_tables.py` |
| Suppl. Fig. 2 (sensitivity of the low-frequency excess) | `figures/FigS_v28_lowfreq_sensitivity.pdf` | `27_lowfreq_sensitivity.py` |
| Suppl. Table 9, Suppl. Fig. 3 (fecundity) | `table_v8_fecundity.tex`, `FigS_v8_fecundity.pdf` | `21_checks_selection.py`, `23_v8_tables.py` |
| Suppl. Tables 10, 11, 18, 20, 21 (thresholds, CpG, groups, two-statistics simulation, counts) | `table_v6_*.tex` | `17_v6_analysis.py` |
| Suppl. Tables 12, 13, 15, 19 (leave-one-out, regression, catalogue versions, expectation) | `table_v7_*.tex` | `18_v7_analysis.py` |
| Suppl. Tables 14, 22 (catalogue QC, odds ratios) | `table_inverted.tex`, `table_or.tex` | `06_make_tex.py` |
| Suppl. Fig. 1 (shared loci) | `Fig1_ss_shared_loci.pdf` | `11_upset.py` |
| Suppl. Fig. 4 (joint allele state) | `Fig2_ss_odds_ratio.pdf` | `16_ss_summary.py` |
| Suppl. Figs. 5–6 (catalogue analysis) | `Fig1_shared_loci.pdf`, `FigS_odds_ratio_populations.pdf` | `11_upset.py`, `10_figures_or.py` |
| Numbers in the text | `results_tex/*numbers*.tex` (LaTeX macros) | scripts 06, 16–27 |

Suppl. Table 16 (effect directions of the well-being files) comes from
`20_direction_check.py`, which needs the downloaded summary statistics.

## Included data

| Path | Content |
|---|---|
| `config/` | trait list and grouping (`traits.tsv`), summary-statistics sources (`sumstats.tsv`, `sumstats_quant.tsv`) |
| `ss_sets/`, `ss_sets_v8/`, `ss_sets_quant/` | lead SNPs from the summary statistics ($p<10^{-5}$, one per ±500 kb), per trait, with risk allele, effect and $p$ |
| `g_sets_ss/`, `g_sets_v8/` | lead SNPs per trait and per group (GRCh38), after joint clumping |
| `g_sets_flip/`, `g_sets_flip2/`, `g_sets_exclude/`, `g_sets_flip_w100000/` | GWAS Catalog associations ($p<5\times10^{-8}$): discordant studies reversed, reversed only if confirmed (others excluded), all excluded, 100-kb window |
| `annotation*.tsv`, `ss_annotation_quant.tsv` | allele pairs, ancestral alleles, GRCh38 positions and 1000 Genomes frequencies (Ensembl REST) |
| `flanks*.tsv` | flanking reference bases for the CpG classification |

The risk allele is the allele that increases disorder risk, neuroticism or
depressive symptoms, or decreases life satisfaction or positive affect; for
height, the height-increasing allele.

## Rebuilding the inputs from the raw data (internet needed)

The included sets can be rebuilt from public data. These steps download
several GB and query the Ensembl REST API; they are not needed to reproduce
the results.

1. **Summary statistics.** `00_download_sumstats.py --config ../config/sumstats.tsv --dir ../sumstats`
   (GWAS Catalog), `00b_download_pgc.sh ../sumstats` (Psychiatric Genomics
   Consortium; some files require registration and are downloaded by hand),
   `00c_download_quant.py --dir ../sumstats` (height, GIANT).
2. **Lead SNPs.** `13_sumstats_leads.py --config ../config/sumstats.tsv --dir ../sumstats --out ../ss_sets`,
   then `14_prepare_ss.py --step rsids|positions|build` (see `run_quant.sh` for
   the height example).
3. **Annotation.** `02d_fetch_ensembl_allpops.py` (alleles, ancestral allele,
   five 1000 Genomes populations, GRCh38), `02c_fetch_flanks.py` (flanking bases).
4. **GWAS Catalog sets.** Download the full associations file from
   https://www.ebi.ac.uk/gwas/docs/file-downloads and run
   `01_build_sets.py --catalog <file> --traits ../config/traits.tsv --out ../g_sets_flip --flip-inverted`;
   `--flip-inverted --flip-studies GCST007337,GCST007338` reverses only the confirmed studies
   (`g_sets_flip2`); then `02_fetch_ensembl.py` / `02b_fetch_allpops.py`.

Each script documents its arguments in its header (`python3 <script> -h`).
Scripts 04 and 05 are from an earlier version of the analysis and are not
needed for the manuscript.

## Requirements

Python ≥ 3.10 with numpy, pandas, scipy, matplotlib, statsmodels and requests
(versions used: see `requirements.txt`).

## Use of AI tools

The analysis scripts and this README were written with the assistance of the
large language model Claude (Anthropic); the authors specified the analyses
and checked the code and its outputs (see Methods of the paper).

## Licence

Code: MIT (see `LICENSE`). Derived data are provided under the terms of the
original GWAS summary statistics and the GWAS Catalog; please cite the
original studies (Supplementary Table 1 of the paper).

## Contact

Toni I. Gossmann, TU Dortmund University — toni.gossmann@tu-dortmund.de
