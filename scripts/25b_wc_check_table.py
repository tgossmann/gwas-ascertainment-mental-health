#!/usr/bin/env python3
"""Table and macros for the winner's-curse estimator check (output of 25_check_wc_estimators.py).

Input : results_tex/v26_wc_check_bins.tsv
Output: results_tex/table_v26_wccheck.tex, results_tex/v26_wc_numbers.tex

Usage : python3 25b_wc_check_table.py --out ../results_tex
"""
import argparse
import os
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="../results_tex")
a = ap.parse_args()
d = pd.read_csv(os.path.join(a.out, "v26_wc_check_bins.tsv"), sep="\t")
EST = [("exp_est", "est"), ("exp_true", "true"), ("exp_mle", "mle"), ("exp_mean", "mean")]
MODEL = {"exponential": "exponential", "heavy-tailed": "heavy-tailed", "alpha": "frequency-dependent"}
BIN = {"all": "all", "<5%": "$<$5\\%", "5-10%": "5--10\\%", "10-20%": "10--20\\%", "20-30%": "20--30\\%",
       "30-50%": "30--50\\%"}


def pp(x):
    return "0.0" if abs(100 * x) < 0.05 else f"{100 * x:+.1f}".replace("-", "$-$")


lines = []
for (ca, co), g in d.groupby(["cases", "controls"], sort=False):
    first_design = True
    for mo, h in g.groupby("model", sort=False):
        first_model = True
        for r in h.itertuples():
            cells = [f"{ca:,} / {co:,}" if first_design else "", MODEL[mo] if first_model else "",
                     BIN[r.bin], f"{r.n:,}", f"{100 * r.obs:.1f}"]
            cells += [pp(r.obs - getattr(r, c)) for c, _ in EST]
            lines.append(" & ".join(cells) + r" \\")
            first_design = first_model = False
        lines.append(r"\addlinespace")
open(os.path.join(a.out, "table_v26_wccheck.tex"), "w").write("\n".join(lines[:-1]) + "\n")

mac = {}
for c, k in EST:
    x = d["obs"] - d[c]
    mac[f"WCMax{k.capitalize()}"] = f"{100 * x.abs().max():.1f}"
    lo = d[d["bin"] == "<5%"]
    mac[f"WCLowMean{k.capitalize()}"] = pp((lo["obs"] - lo[c]).mean())
    mac[f"WCLowMax{k.capitalize()}"] = f"{100 * (lo['obs'] - lo[c]).abs().max():.1f}"
with open(os.path.join(a.out, "v26_wc_numbers.tex"), "w") as f:
    for k, v in mac.items():
        f.write(f"\\providecommand{{\\{k}}}{{}}\\renewcommand{{\\{k}}}{{{v}}}\n")
print(mac)
