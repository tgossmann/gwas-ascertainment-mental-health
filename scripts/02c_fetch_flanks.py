#!/usr/bin/env python3
"""Fetch the GRCh38 reference base of every lead SNP plus one flanking base on
each side (Ensembl REST, POST /sequence/region, 50 regions per request), to
classify SNPs by CpG context. Needs internet access to rest.ensembl.org;
resumable.

Input : lead_positions.tsv (rsid, chr, pos; GRCh38)
Output: <out> with columns rsid chr pos context   (3 bases, forward strand)

Usage : python3 02c_fetch_flanks.py --positions ../lead_positions.tsv --out ../flanks.tsv
"""
import argparse
import json
import os
import time
import requests

ap = argparse.ArgumentParser()
ap.add_argument("--positions", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--server", default="https://rest.ensembl.org")
ap.add_argument("--batch", type=int, default=50)
args = ap.parse_args()

rows = [l.rstrip("\n").split("\t") for l in open(args.positions)][1:]
done = set()
if os.path.exists(args.out):
    with open(args.out) as f:
        next(f, None)
        done = {l.split("\t", 1)[0] for l in f}
todo = [r for r in rows if r[0] not in done]
print(f"{len(rows)} SNPs, {len(done)} done, {len(todo)} to fetch")
fout = open(args.out, "a")
if not done:
    fout.write("rsid\tchr\tpos\tcontext\n")
url = f"{args.server}/sequence/region/human"
hdr = {"Content-Type": "application/json", "Accept": "application/json"}
t0 = time.time()
for start in range(0, len(todo), args.batch):
    chunk = todo[start:start + args.batch]
    regions = {f"{c}:{int(p) - 1}..{int(p) + 1}:1": rs for rs, c, p in chunk}
    data = None
    for attempt in range(6):
        try:
            r = requests.post(url, headers=hdr, timeout=120,
                              data=json.dumps({"regions": list(regions)}))
            if r.ok:
                data = r.json()
                break
            if r.status_code == 429:
                time.sleep(float(r.headers.get("Retry-After", 5)))
                continue
        except requests.exceptions.RequestException as e:
            print(f"\n  {type(e).__name__}, retry", flush=True)
        time.sleep(min(60, 5 * 2 ** attempt))
    if data is None:
        print(f"\n  batch at {start} failed; rerun later to fill in", flush=True)
        continue
    for d in data:
        q = d.get("query") or d.get("id", "")
        seq = d.get("seq", "")
        rs = regions.get(q)
        if rs is None:      # match by coordinates if the query is not echoed
            loc = d.get("id", "").split(":")
            for k, v in regions.items():
                if len(loc) >= 4 and k.startswith(f"{loc[2]}:{loc[3]}.."):
                    rs = v
        if rs and len(seq) == 3:
            c, p = next((cc, pp) for r0, cc, pp in chunk if r0 == rs)
            fout.write(f"{rs}\t{c}\t{p}\t{seq.upper()}\n")
    fout.flush()
    n = min(start + args.batch, len(todo))
    print(f"  {n}/{len(todo)}  (~{(len(todo) - n) / (n / max(time.time() - t0, 1)) / 60:.0f} min left)",
          end="\r", flush=True)
    time.sleep(0.07)
fout.close()
print("\ndone")
