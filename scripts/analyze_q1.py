"""Q1: how far do real trusses deviate from the affine cross-property identity kappa_ij = (k_s/E_s) C_ijkk?

Loads kappa.npz (label_kappa.py) and a stiffness file (label_stiffness.py) for the same structures
and prints the key statistics. Both tensors are normalized by base-material properties.

Example:
    python scripts/analyze_q1.py --kappa .../kappa.npz --stiff .../stiffness_rho0.15.npz
"""
import argparse

import numpy as np


def voigt_contraction(C):
    """C_iikk for i = 1..3 from a Voigt (6,6) stiffness: row sums of the normal block."""
    return C[:, :3, :3].sum(axis=2)


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return np.corrcoef(ra, rb)[0, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kappa", required=True)
    ap.add_argument("--stiff", required=True)
    args = ap.parse_args()
    K = np.load(args.kappa)
    S = np.load(args.stiff)
    common, ik, is_ = np.intersect1d(K["idx"], S["idx"], return_indices=True)
    kap = K["kappa"][ik]
    C = S["C"][is_]
    rho = float(S["rho"])
    ok = np.isfinite(kap).all(axis=(1, 2)) & np.isfinite(C).all(axis=(1, 2)) & K["connected"][ik]
    kap, C = kap[ok], C[ok]
    kd = np.einsum("nii->ni", kap)                  # kappa_ii / k_s
    ckk = voigt_contraction(C)                       # C_iikk / E_s
    ratio = kd / ckk                                 # affine identity -> 1

    # engineering moduli
    Sinv = np.linalg.inv(C)
    E = 1.0 / np.einsum("nii->ni", Sinv[:, :3, :3])  # Young's moduli E1..E3
    Kb = 1.0 / Sinv[:, :3, :3].sum(axis=(1, 2))      # Reuss bulk modulus

    q = lambda a: np.percentile(a, [1, 5, 25, 50, 75, 95, 99])  # noqa: E731
    np.set_printoptions(precision=4, suppress=True, linewidth=120)
    print(f"structures analysed: {ok.sum()} (rho = {rho}, beam = {S['beam']})")
    print("percentiles                         1%      5%      25%     50%     75%     95%     99%")
    print("kappa_ii / C_iikk (identity -> 1) ", q(ratio.ravel()))
    print("kappa_ii / rho                    ", q(kd.ravel() / rho))
    print("E_i / rho                         ", q(E.ravel() / rho))
    print("E_i/(E_s rho) / [kappa_ii/(k_s rho)]", q((E / kd).ravel()))
    print("\nrank correlations (Spearman) across structures and directions:")
    print(f"  kappa_ii vs C_iikk : {spearman(kd.ravel(), ckk.ravel()):.3f}")
    print(f"  kappa_ii vs E_i    : {spearman(kd.ravel(), E.ravel()):.3f}")
    print(f"  tr(kappa) vs bulk K: {spearman(kd.sum(1), Kb):.3f}")
    # how much of the joint (E, kappa) space is reachable: spread of E at fixed kappa
    bins = np.quantile(kd.ravel(), np.linspace(0, 1, 11))
    which = np.clip(np.digitize(kd.ravel(), bins[1:-1]), 0, 9)
    print("\nspread of E_i at fixed kappa_ii (deciles of kappa):  E_i/rho  [5%, 50%, 95%]")
    for b in range(10):
        e = E.ravel()[which == b] / rho
        print(f"  kappa/rho in [{bins[b] / rho:.3f}, {bins[b + 1] / rho:.3f}]  ->  "
              f"[{np.percentile(e, 5):.4f}, {np.median(e):.4f}, {np.percentile(e, 95):.4f}]")


if __name__ == "__main__":
    main()
