"""Cohen's kappa for the error coding filled in error_sample.csv (see export_error_sample.py).

Reports agreement coder_A vs coder_B and, if the column is filled, each coder vs ai_code.
Rough reading (Landis & Koch, 1977): 0.61-0.80 substantial, > 0.80 almost perfect.

Usage: python src/kappa.py results/error_sample.csv
"""
import sys
from collections import Counter
import pandas as pd

def cohen_kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan"), 0.0
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return ((po - pe) / (1 - pe) if pe < 1 else 1.0), po

def main(path):
    D = pd.read_csv(path, encoding="utf-8-sig", dtype=str).fillna("")
    for c in ["coder_A", "coder_B", "ai_code"]:
        D[c] = D[c].str.strip().str.lower()
    pairs = [("coder_A", "coder_B"), ("coder_A", "ai_code"), ("coder_B", "ai_code")]
    for x, y in pairs:
        sub = D[(D[x] != "") & (D[y] != "")]
        if sub.empty:
            continue
        k, po = cohen_kappa(list(sub[x]), list(sub[y]))
        print(f"{x} vs {y}: n = {len(sub)}, raw agreement = {po:.3f}, Cohen's kappa = {k:.3f}")
        for t, g in sub.groupby("error_type"):
            kt, pt = cohen_kappa(list(g[x]), list(g[y]))
            print(f"    {t:15s} n = {len(g):3d}, agreement = {pt:.3f}, kappa = {kt:.3f}")
    both = D[(D.coder_A != "") & (D.coder_B != "")]
    dis = both[both.coder_A != both.coder_B]
    if len(dis):
        print(f"\n{len(dis)} disagreements to resolve by discussion:")
        print(dis[["error_id", "text", "coder_A", "coder_B"]].to_string(index=False))

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/error_sample.csv")
