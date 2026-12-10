"""Check the tensor cross-property bound  eps:C:eps / E_s <= tr(eps kappa eps^T) / k_s  for all strains,
i.e. the largest generalized eigenvalue of (C, M(kappa)) is <= 1, on labeled datasets.
Special cases: trace bound C_iijj <= tr kappa; directional C_iiii <= kappa_ii (so E_i <= kappa_ii);
shear C_44 <= (kappa_22 + kappa_33)/4.

Example: python scripts/check_tensor_bound.py --data data/gen1M --rhos 0.05 0.15 0.30
"""
import os
# one BLAS thread per worker process: many processes x many OpenBLAS threads exceeds the per-user thread limit
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from trussthermo.bounds import tensor_bound_ratio  # noqa: E402

_C = _K = None


def _init(C, K):
    global _C, _K
    _C, _K = C, K


def _work(i):
    return tensor_bound_ratio(_C[i], _K[i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--rhos", nargs="+", default=["0.05", "0.15", "0.30"])
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    K = np.load(os.path.join(a.data, "kappa.npz"))
    W = a.workers or int(os.environ.get("SLURM_CPUS_ON_NODE", len(os.sched_getaffinity(0))))
    for r in a.rhos:
        S = np.load(os.path.join(a.data, f"stiffness_rho{r}.npz"))
        C = S["C"]
        kap = K["kappa"] / float(K["rho"]) * float(r)            # kappa scales exactly with rho in the network model
        with Pool(W, initializer=_init, initargs=(C, kap)) as pool:
            ratio = np.array(pool.map(_work, range(len(C)), chunksize=2000))
        dirn = (np.einsum("nii->ni", C)[:, :3] / np.einsum("nii->ni", kap)).max()
        shear = (C[:, 3, 3] / ((kap[:, 1, 1] + kap[:, 2, 2]) / 4)).max()
        print(f"{a.data} rho={r}: n={len(C)}  max ratio {ratio.max():.6f}  violations(>1+1e-6) {(ratio > 1 + 1e-6).sum()}"
              f"  median {np.median(ratio):.3f}  | max C_iiii/kappa_ii {dirn:.6f}  max C44/((k22+k33)/4) {shear:.4f}", flush=True)


if __name__ == "__main__":
    main()
