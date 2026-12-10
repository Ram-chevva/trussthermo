"""H2: joint vs separate training across seeds (paired Wilcoxon signed-rank on median relative error).

Example: python scripts/h2_stats.py --runs runs --prefix h2s_gnn --seeds 0 1 2 3 4
"""
import argparse
import json
import os

import numpy as np
from scipy.stats import wilcoxon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    a = ap.parse_args()
    def load(t, s):
        with open(os.path.join(a.runs, f"{a.prefix}_{t}_s{s}", "result.json")) as f:
            return json.load(f)["summary"]
    print(f"{'block':8s} {'separate rel.err (mean±sd)':28s} {'joint rel.err (mean±sd)':28s} joint better  Wilcoxon p")
    for g, sep in [("kappa", "kappa"), ("C@0.05", "stiff"), ("C@0.15", "stiff"), ("C@0.30", "stiff")]:
        s = np.array([load(sep, k)[g]["MAPE_median_mean"] for k in a.seeds])
        j = np.array([load("joint", k)[g]["MAPE_median_mean"] for k in a.seeds])
        p = wilcoxon(s, j).pvalue if len(s) >= 5 else float("nan")
        print(f"{g:8s} {s.mean():.4f} ± {s.std(ddof=1):.4f}{'':12s} {j.mean():.4f} ± {j.std(ddof=1):.4f}{'':12s} "
              f"{int((j < s).sum())}/{len(s)}          {p:.4f}")
    print("note: with 5 seeds the smallest attainable two-sided Wilcoxon p is 0.0625")


if __name__ == "__main__":
    main()
