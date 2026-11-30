#!/usr/bin/env python3
"""Download the summary statistics of the quantitative control traits (v8).

HGT: height, Yengo et al. 2022 (GIANT), European ancestry, without 23andMe.
SBP: systolic blood pressure, Evangelou et al. 2018 (PubMed 30224653); the GWAS
     Catalog accession is looked up via the Catalog REST API and the harmonised
     file (or the largest submitted file) downloaded.

Needs internet access (cnsgenomics.com, www.ebi.ac.uk, ftp.ebi.ac.uk);
resumable (skips complete files).

Usage : python3 00c_download_quant.py --dir ../sumstats
"""
import argparse
import json
import os
import re
import sys
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
args = ap.parse_args()
os.makedirs(args.dir, exist_ok=True)
FTP = "https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics"
HEIGHT_URLS = [
    "https://cnsgenomics.com/data/giant_2022/GIANT_HEIGHT_YENGO_2022_GWAS_SUMMARY_STATS_EUR.gz",
]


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


def done(dest):
    return os.path.exists(dest) and os.path.getsize(dest) > 1_000_000


def listing(url):
    try:
        with urllib.request.urlopen(url + "/", timeout=60) as r:
            return re.findall(r'href="([^"?/][^"]*)"', r.read().decode("utf-8", "replace"))
    except Exception as e:
        print(f"  cannot list {url}: {e}")
        return []


def folder(acc):
    n = int(acc[4:])
    width = len(acc) - 4
    lo = (n - 1) // 1000 * 1000 + 1
    return f"{FTP}/GCST{lo:0{width}d}-GCST{lo + 999:0{width}d}/{acc}"


# ---------------------------------------------------------------- height
dest = os.path.join(args.dir, "HGT_Yengo2022_EUR.tsv.gz")
if done(dest):
    print("HGT: already there")
else:
    for u in HEIGHT_URLS:
        try:
            print(f"HGT: {u}")
            fetch(u, dest)
            break
        except Exception as e:
            print(f"  failed: {e}")
    else:
        print("HGT: download failed. Get GIANT_HEIGHT_YENGO_2022_GWAS_SUMMARY_STATS_EUR.gz from the GIANT "
              f"consortium data page by hand and save it as {dest}", file=sys.stderr)

# ---------------------------------------------------------------- systolic blood pressure
dest = os.path.join(args.dir, "SBP_Evangelou2018.tsv.gz")
if done(dest):
    print("SBP: already there")
else:
    api = "https://www.ebi.ac.uk/gwas/rest/api/studies/search/findByPublicationIdPubmedId?pubmedId=30224653"
    acc = None
    try:
        with urllib.request.urlopen(api, timeout=60) as r:
            studies = json.load(r)["_embedded"]["studies"]
        cand = [(s["accessionId"], s["diseaseTrait"]["trait"], s.get("fullPvalueSet")) for s in studies]
        for c in cand:
            print(f"  {c[0]}  {c[1]}  full summary statistics: {c[2]}")
        sbp = [c for c in cand if "systolic" in c[1].lower() and c[2]]
        acc = sbp[0][0] if sbp else None
    except Exception as e:
        print(f"  Catalog API failed: {e}")
    if acc is None:
        print("SBP: no accession found; look up Evangelou 2018 systolic blood pressure in the GWAS Catalog "
              f"and save its summary statistics as {dest}", file=sys.stderr)
    else:
        open(os.path.join(args.dir, "SBP_accession.txt"), "w").write(acc + "\n")
        url = folder(acc)
        hm = [f for f in listing(url + "/harmonised") if f.endswith(".h.tsv.gz")]
        if hm:
            src = f"{url}/harmonised/{hm[0]}"
        else:
            top = [f for f in listing(url) if re.search(r"\.(tsv|txt|csv)(\.gz)?$", f)
                   and not re.search(r"readme|md5|checksum|yaml|json", f, re.I)]

            def size(f):
                try:
                    req = urllib.request.Request(f"{url}/{f}", method="HEAD")
                    with urllib.request.urlopen(req, timeout=60) as r:
                        return int(r.headers.get("Content-Length", 0))
                except Exception:
                    return 0
            src = f"{url}/{max(top, key=size)}" if top else None
        if src is None:
            print(f"SBP {acc}: no file found at {url}", file=sys.stderr)
        else:
            print(f"SBP {acc}: {src}")
            if not src.endswith(".gz"):
                dest = dest[:-3]
                print(f"  (not gzipped; saved as {dest} -- rename the file in config/sumstats_quant.tsv)")
            fetch(src, dest)
print("done")
