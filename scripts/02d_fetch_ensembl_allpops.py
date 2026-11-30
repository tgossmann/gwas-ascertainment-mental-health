#!/usr/bin/env python3
"""Annotate rsIDs with allele pair, Ensembl ancestral allele and the allele
frequencies of all five 1000 Genomes super-populations (EUR, AFR, EAS, SAS,
AMR) in one pass, via the Ensembl REST API (POST /variation). Same rules as
02_fetch_ensembl_v2.py; output has the columns of annotation_allpops.tsv.
Needs internet access to rest.ensembl.org; resumable.

Output: annotation.tsv with columns
  rsid  ref  alt  ancestral  af_eur_alt  af_afr_alt  n_mappings

Usage : python3 02d_fetch_ensembl_allpops.py --rsids ../ss_sets/ss_rsids_new.txt --out ../ss_annotation.tsv

Alternative: if the PhyloGWAS/PhyloSignal pool annotation (Ensembl r111 AA +
ALFA EUR) is available, convert it to the same columns and skip this step.
"""
import argparse
import json
import os
import time
import requests

ap = argparse.ArgumentParser()
ap.add_argument("--rsids", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--server", default="https://rest.ensembl.org")
ap.add_argument("--batch", type=int, default=10,
                help="IDs per request; population data make large batches slow")
ap.add_argument("--timeout", type=int, default=180)
ap.add_argument("--max-third", type=float, default=0.01,
                help="max EUR frequency of alleles beyond the top two")
args = ap.parse_args()

ids = [l.strip() for l in open(args.rsids) if l.strip()]
done = set()
if os.path.exists(args.out):
    with open(args.out) as f:
        next(f, None)
        done = {l.split("\t", 1)[0] for l in f}
todo = [i for i in ids if i not in done]
print(f"{len(ids)} rsIDs, {len(done)} already done, {len(todo)} to fetch")

new = not os.path.exists(args.out)
fout = open(args.out, "a")
if new:
    fout.write("rsid\tref\talt\tancestral\taf_eur_alt\taf_afr_alt\tn_mappings\tallele_string\teur_freqs\taf_eas_alt\taf_sas_alt\taf_amr_alt\tchr38\tpos38\n")

POPS = {"1000GENOMES:phase_3:EUR": "eur", "1000GENOMES:phase_3:AFR": "afr", "1000GENOMES:phase_3:EAS": "eas",
        "1000GENOMES:phase_3:SAS": "sas", "1000GENOMES:phase_3:AMR": "amr"}
url = f"{args.server}/variation/homo_sapiens?pops=1"
hdr = {"Content-Type": "application/json", "Accept": "application/json"}

def write_variant(rsid, v):
    """Allele pair = the two most frequent alleles in 1000G EUR. Multi-allelic
    dbSNP records (e.g. A/G/T with a very rare third allele) are kept as long
    as the remaining alleles have EUR frequency < --max-third."""
    maps = [m for m in v.get("mappings", []) if m.get("assembly_name") == "GRCh38"
            and m.get("seq_region_name") in {str(i) for i in range(1, 23)}]
    raw = maps[0].get("allele_string", "") if len(maps) == 1 else ""
    blank = f"{rsid}\t\t\t\t\t\t{len(maps)}\t{raw}\t\t\t\t\t\t\n"
    if len(maps) != 1:
        fout.write(blank)
        return
    m = maps[0]
    alleles = [a for a in raw.split("/") if a in ("A", "C", "G", "T")]
    if len(alleles) < 2:
        fout.write(blank)              # indel or odd record
        return
    freq = {k: {} for k in POPS.values()}
    for p in v.get("populations", []):
        key = POPS.get(p.get("population"))
        if key and p.get("allele") in alleles:
            freq[key][p["allele"]] = float(p.get("frequency") or 0)
    eur = freq["eur"]
    if len(alleles) == 2:
        pair = alleles
    else:
        if not eur:
            fout.write(blank)
            return
        ranked = sorted(alleles, key=lambda a: -eur.get(a, 0))
        if sum(eur.get(a, 0) for a in ranked[2:]) >= args.max_third:
            fout.write(blank)          # genuinely multi-allelic in Europeans
            return
        pair = sorted(ranked[:2], key=lambda a: alleles.index(a))
    ref, alt = pair
    anc = (m.get("ancestral_allele") or "").upper()

    def af(pop):
        f = freq[pop]
        if ref not in f and alt not in f:
            return ""
        fr, fa = f.get(ref, 0), f.get(alt, 0)
        if fr + fa == 0:
            return ""
        return fa / (fr + fa)          # renormalised to the two-allele pair
    fout.write(f"{rsid}\t{ref}\t{alt}\t{anc}\t{af('eur')}\t{af('afr')}\t1\t{raw}\t"
               f"{','.join(f'{k}:{x:.4g}' for k, x in sorted(eur.items()))}\t{af('eas')}\t{af('sas')}\t{af('amr')}\t{m.get('seq_region_name', '')}\t{m.get('start', '')}\n")


def request(method, u, **kw):
    """One request with retries; returns parsed JSON or None."""
    for attempt in range(5):
        try:
            r = requests.request(method, u, headers=hdr, timeout=args.timeout, **kw)
        except requests.exceptions.RequestException as e:
            print(f"\n  {type(e).__name__}, retry {attempt + 1}/5", flush=True)
            time.sleep(min(60, 5 * 2 ** attempt))
            continue
        if r.status_code == 429:
            time.sleep(float(r.headers.get("Retry-After", 5)))
            continue
        if r.ok:
            return r.json()
        if r.status_code in (400, 404):      # unknown/merged rsID
            return {}
        time.sleep(min(60, 5 * 2 ** attempt))
    return None


single = f"{args.server}/variation/human/{{}}?pops=1"
t0 = time.time()
for start in range(0, len(todo), args.batch):
    chunk = todo[start:start + args.batch]
    data = None
    for attempt in range(2):            # batch request, two tries
        try:
            r = requests.post(url, headers=hdr, data=json.dumps({"ids": chunk}), timeout=args.timeout)
            if r.ok:
                data = r.json()
                break
            if r.status_code == 429:
                time.sleep(float(r.headers.get("Retry-After", 5)))
        except requests.exceptions.RequestException as e:
            print(f"\n  batch at {start}: {type(e).__name__}", flush=True)
    if data is None:                     # fallback: one SNP at a time
        print(f"\n  batch at {start}: switching to single-SNP requests", flush=True)
        data = {}
        for rsid in chunk:
            v = request("GET", single.format(rsid))
            if v:
                data[rsid] = v
    for rsid in chunk:
        if data.get(rsid):
            write_variant(rsid, data[rsid])
    fout.flush()
    done_n = min(start + args.batch, len(todo))
    rate = done_n / max(time.time() - t0, 1)
    print(f"  {done_n}/{len(todo)}  (~{(len(todo) - done_n) / rate / 60:.0f} min left)", end="\r", flush=True)
    time.sleep(0.07)
fout.close()
print("\ndone")
