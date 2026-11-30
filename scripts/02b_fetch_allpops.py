#!/usr/bin/env python3
"""Add 1000 Genomes East Asian (EAS), South Asian (SAS) and American (AMR)
allele frequencies to an existing annotation (output of 02_fetch_ensembl_v2.py).

The allele pair (ref/alt) and ancestral allele are taken unchanged from the
existing annotation, so all populations refer to the same two alleles; only
the frequencies are new. Uses the Ensembl REST API (needs internet access to
rest.ensembl.org); resumable, like 02_fetch_ensembl_v2.py.

Output: <out> = all columns of the input annotation plus
        af_eas_alt  af_sas_alt  af_amr_alt   (alt frequency, renormalised
        to the two-allele pair; empty if the population has no data)

Usage : python3 02b_fetch_allpops.py --annotation ../annotation.tsv \
            --out ../annotation_allpops.tsv
"""
import argparse
import json
import os
import time
import requests

ap = argparse.ArgumentParser()
ap.add_argument("--annotation", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--server", default="https://rest.ensembl.org")
ap.add_argument("--batch", type=int, default=10)
ap.add_argument("--timeout", type=int, default=180)
args = ap.parse_args()

POPS = {"1000GENOMES:phase_3:EAS": "eas", "1000GENOMES:phase_3:SAS": "sas",
        "1000GENOMES:phase_3:AMR": "amr"}
NEW = ["af_eas_alt", "af_sas_alt", "af_amr_alt"]

with open(args.annotation) as f:
    header = f.readline().rstrip("\n").split("\t")
    rows = [l.rstrip("\n").split("\t") for l in f if l.strip()]
col = {c: i for i, c in enumerate(header)}
ann = {r[0]: r for r in rows}
# only SNPs with a usable allele pair need new frequencies
need = [r[0] for r in rows if r[col["ref"]] and r[col["alt"]]]

done = set()
if os.path.exists(args.out):
    with open(args.out) as f:
        next(f, None)
        done = {l.split("\t", 1)[0] for l in f}
todo = [i for i in need if i not in done]
print(f"{len(rows)} annotated rsIDs, {len(need)} with an allele pair, "
      f"{len(done)} already done, {len(todo)} to fetch")

new = not os.path.exists(args.out)
fout = open(args.out, "a")
if new:
    fout.write("\t".join(header + NEW) + "\n")


def freqs(rsid, v):
    ref, alt = ann[rsid][col["ref"]], ann[rsid][col["alt"]]
    fr = {k: {} for k in POPS.values()}
    for p in v.get("populations", []):
        key = POPS.get(p.get("population"))
        if key and p.get("allele") in (ref, alt):
            fr[key][p["allele"]] = float(p.get("frequency") or 0)
    out = []
    for k in ("eas", "sas", "amr"):
        a, b = fr[k].get(ref, 0), fr[k].get(alt, 0)
        out.append("" if a + b == 0 else f"{b / (a + b):.6g}")
    return out


def write(rsid, v):
    fout.write("\t".join(ann[rsid] + (freqs(rsid, v) if v else ["", "", ""])) + "\n")


hdr = {"Content-Type": "application/json", "Accept": "application/json"}
url = f"{args.server}/variation/homo_sapiens?pops=1"
single = f"{args.server}/variation/human/{{}}?pops=1"


def get_single(rsid):
    for attempt in range(5):
        try:
            r = requests.get(single.format(rsid), headers=hdr, timeout=args.timeout)
        except requests.exceptions.RequestException as e:
            print(f"\n  {type(e).__name__}, retry {attempt + 1}/5", flush=True)
            time.sleep(min(60, 5 * 2 ** attempt))
            continue
        if r.status_code == 429:
            time.sleep(float(r.headers.get("Retry-After", 5)))
            continue
        if r.ok:
            return r.json()
        if r.status_code in (400, 404):
            return {}
        time.sleep(min(60, 5 * 2 ** attempt))
    return None


if __name__ == "__main__":
    t0 = time.time()
    for start in range(0, len(todo), args.batch):
        chunk = todo[start:start + args.batch]
        data = None
        for attempt in range(2):
            try:
                r = requests.post(url, headers=hdr, data=json.dumps({"ids": chunk}),
                                  timeout=args.timeout)
                if r.ok:
                    data = r.json()
                    break
                if r.status_code == 429:
                    time.sleep(float(r.headers.get("Retry-After", 5)))
            except requests.exceptions.RequestException as e:
                print(f"\n  batch at {start}: {type(e).__name__}", flush=True)
        if data is None:
            print(f"\n  batch at {start}: switching to single-SNP requests", flush=True)
            data = {}
            for rsid in chunk:
                v = get_single(rsid)
                if v is not None:
                    data[rsid] = v
        for rsid in chunk:
            if rsid in data:            # failed requests are left for a rerun
                write(rsid, data[rsid])
        fout.flush()
        n = min(start + args.batch, len(todo))
        rate = n / max(time.time() - t0, 1)
        print(f"  {n}/{len(todo)}  (~{(len(todo) - n) / rate / 60:.0f} min left)",
              end="\r", flush=True)
        time.sleep(0.07)
    fout.close()
    print("\ndone")
