"""Cross-check our beam-FE stiffness against the stiffness labels shipped with the ETH truss dataset.
Both are 9-component orthotropic vectors C11 C12 C13 C22 C23 C33 C44 C55 C66 (C / E_s).
Error per structure is |ours - theirs| / max|theirs|; also checks x<->y swapped component order.
"""
import argparse
import os

import numpy as np

C9 = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2), (3, 3), (4, 4), (5, 5)]
NAMES = ["C11", "C12", "C13", "C22", "C23", "C33", "C44", "C55", "C66"]
SWAP_XY = [3, 1, 4, 0, 2, 5, 7, 6, 8]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ours", required=True)
    a = ap.parse_args()
    theirs = np.loadtxt(os.path.join(a.data, "stiffness-vec.csv"), delimiter=",", ndmin=2)
    S = np.load(a.ours)
    ours = np.stack([S["C"][:, i, j] for i, j in C9], axis=1)
    theirs = theirs[S["idx"]]
    print(f"structures compared: {len(ours)}   our model: rho={float(S['rho'])} beam={S['beam']} nu={float(S['nu'])}")
    q = lambda x: np.percentile(x, [50, 90, 99, 99.9, 100])  # noqa: E731
    np.set_printoptions(precision=6, suppress=False, linewidth=160)
    scale = np.abs(theirs).max(1)
    for tag, o in [("as is", ours), ("x<->y swapped", ours[:, SWAP_XY])]:
        err = np.abs(o - theirs).max(1) / scale
        print(f"\n[{tag}] max-component error / max|C|   percentiles 50/90/99/99.9/100:", q(err))
        print(f"  structures within 1e-4: {(err < 1e-4).mean():.4%}   within 1e-2: {(err < 1e-2).mean():.4%}")
    err = np.abs(ours - theirs).max(1) / scale
    comp = np.abs(ours - theirs) / scale[:, None]
    print("\nper-component median error (as is):", dict(zip(NAMES, np.round(np.median(comp, 0), 8).tolist())))
    worst = np.argsort(err)[-5:][::-1]
    print("\nworst 5 structures (as is): index, error, ours C11/C22/C44, theirs C11/C22/C44")
    for w in worst:
        print(f"  {S['idx'][w]:7d}  {err[w]:.3e}  {ours[w, [0, 3, 6]]}  {theirs[w, [0, 3, 6]]}")
    np.savez_compressed(os.path.join(os.path.dirname(a.ours), "compare_eth.npz"), idx=S["idx"], err=err)


if __name__ == "__main__":
    main()
