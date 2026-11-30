#!/usr/bin/env python3
"""Download GWAS Catalog harmonised summary statistics (*.h.tsv.gz) for the
studies listed in config/sumstats.tsv (column 'study' = GCST accession).
Rows without a GCST accession (PGC files) are skipped: download those by hand
into the same folder under the file name given in the config.

Needs internet access to ftp.ebi.ac.uk; resumable (skips complete files).

Usage : python3 00_download_sumstats.py --config ../config/sumstats.tsv --dir ../sumstats
"""
import argparse
import os
import re
import sys
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--dir", required=True)
args = ap.parse_args()
os.makedirs(args.dir, exist_ok=True)
BASE = "https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics"


def folder(acc):
    n = int(acc[4:])
    width = len(acc) - 4
    lo = (n - 1) // 1000 * 1000 + 1
    return f"{BASE}/GCST{lo:0{width}d}-GCST{lo + 999:0{width}d}/{acc}"


def listing(url):
    try:
        with urllib.request.urlopen(url + "/", timeout=60) as r:
            return re.findall(r'href="([^"?/][^"]*)"', r.read().decode("utf-8", "replace"))
    except Exception as e:
        print(f"  cannot list {url}: {e}")
        return []


def fetch(url, dest):
    tmp = dest + ".part"
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        got = 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            got += len(b)
            if total:
                print(f"\r  {got / 1e6:,.0f} / {total / 1e6:,.0f} MB", end="", flush=True)
    os.replace(tmp, dest)
    print()


rows = [l.rstrip("\n").split("\t") for l in open(args.config) if l.strip() and not l.startswith("#")]
head, rows = rows[0], rows[1:]
ci = {c: i for i, c in enumerate(head)}
for r in rows:
    trait, study, fname = r[ci["trait"]], r[ci["study"]], r[ci["file"]]
    dest = os.path.join(args.dir, fname)
    if os.path.exists(dest) and os.path.getsize(dest) > 1_000_000:
        print(f"{trait} {study}: already there")
        continue
    if not study.startswith("GCST"):
        print(f"{trait}: download by hand -> {dest}")
        continue
    url = folder(study)
    files = listing(url + "/harmonised")
    hm = [f for f in files if f.endswith(".h.tsv.gz")]
    if hm:
        src = f"{url}/harmonised/{hm[0]}"
    else:                                  # no harmonised file: take the submitted one
        top = [f for f in listing(url) if re.search(r"\.(tsv|txt|csv)(\.gz)?$", f)
               and not re.search(r"readme|md5|checksum|yaml|json", f, re.I)]
        if not top:
            print(f"{trait} {study}: no summary statistics file found at {url}")
            continue
        # several candidates: take the largest file (descriptions are small)
        def size(f):
            try:
                req = urllib.request.Request(f"{url}/{f}", method="HEAD")
                with urllib.request.urlopen(req, timeout=60) as r:
                    return int(r.headers.get("Content-Length", 0))
            except Exception:
                return 0
        best = max(top, key=size)
        src = f"{url}/{best}"
        print(f"{trait} {study}: no harmonised file, using {best} (of {len(top)} candidates)")
    print(f"{trait} {study}: {src}")
    try:
        fetch(src, dest)
    except Exception as e:
        print(f"  failed: {e}; rerun to retry", file=sys.stderr)
print("done")
