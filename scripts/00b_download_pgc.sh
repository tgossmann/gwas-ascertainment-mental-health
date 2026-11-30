#!/bin/bash
# Download the PGC summary statistics (European ancestry) from figshare.
# Resumable: curl -C - continues interrupted downloads; finished files are skipped.
# Usage: bash 00b_download_pgc.sh ../sumstats
set -u
dir=${1:-../sumstats}
mkdir -p "$dir"
get () {   # file name, figshare file id, size in MB (for information)
  if [ -s "$dir/$1" ] && [ ! -e "$dir/$1.part" ]; then echo "$1: already there"; return; fi
  echo "== $1 (~$3 MB)"
  touch "$dir/$1.part"
  curl -L --retry 5 -C - -o "$dir/$1" "https://ndownloader.figshare.com/files/$2" && rm -f "$dir/$1.part"
}
get MDD_PGC2025_EUR.tsv.gz        52419704 234   # pgc-mdd2025_no23andMe_eur_v3-49-24-11_formatted.tsv.gz
get ANX_PGC2026_EUR.tsv.gz        62089324 346   # ANX_2026_daner_fullANX_v12_woUTAH_11022026.gz
get PTSD_PGC2024_EUR.tsv.gz       47850151 254   # eur_ptsd_pcs_v4_aug3_2021.vcf.gz
get SCZ_PGC2022_EUR.tsv.gz        34517828 240   # PGC3_SCZ_wave3.european.autosome.public.v3.vcf.tsv.gz
get BIP_PGC2024_EUR.tsv.gz        49760772 347   # bip2024_eur_no23andMe.gz
get ADHD_PGC2022.tsv.gz           40036684 201   # ADHD2022_iPSYCH_deCODE_PGC.meta.gz
get ASD_PGC2019.tsv.gz            28169292 183   # iPSYCH-PGC_ASD_Nov2017.gz
get AN_PGC2019.tsv.gz             28169271 319   # pgcAN2.2019-07.vcf.tsv.gz
get OCD_PGC2025_EUR.tsv.gz        53357735 310   # daner_OCD_full_wo23andMe_190522.gz
echo done
