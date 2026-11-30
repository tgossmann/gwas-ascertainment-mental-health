#!/bin/bash
# Quantitative control traits (v8): download, lead SNPs, Ensembl annotation.
# Run from popgen_mental/scripts on the Mac:   bash run_quant.sh
# Needs internet (GIANT/cnsgenomics, GWAS Catalog, Ensembl REST). Resumable: rerun if interrupted.
set -e
cd "$(dirname "$0")"
echo "== 1/4 download"
python3 00c_download_quant.py --dir ../sumstats
echo "== 2/4 lead SNPs (p < 1e-5, one per 500 kb)"
python3 13_sumstats_leads.py --config ../config/sumstats_quant.tsv --dir ../sumstats --out ../ss_sets_quant
echo "== 3/4 rsIDs that still need an annotation"
python3 14_prepare_ss.py --step rsids --ss ../ss_sets_quant --base ..
echo "== 4/4 Ensembl annotation (5 populations, GRCh38 positions)"
python3 02d_fetch_ensembl_allpops.py --rsids ../ss_sets_quant/ss_rsids_new.txt --out ../ss_annotation_quant.tsv
echo "== finished: tell Claude"
