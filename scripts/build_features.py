"""Extra inputs for the MLP baselines (run once on a CPU node, after build_graphs.py).

Output: features.npz with
    phys (N, 22) float32 : connectivity physics the 25 descriptors miss
        n_nodes, n_struts, coordination Z = 2m/n, periodic Maxwell count m - 3n + 3,
        floppy modes / n, states of self-stress / n   (pin-jointed rigidity matrix, Gamma point)
        8 smallest non-zero eigenvalues of the pin-jointed stiffness matrix R^T diag(1/L) R / its mean
        8 smallest non-zero eigenvalues of the conductance Laplacian (weights 1/L) / its mean
    raw  (N, 459) float32 : the full Zheng octant encoding, fixed length
        upper triangle of the symmetrized 27x27 adjacency (351), 27x3 node positions (81), node-used flags (27)
(The affine conductivity / stretch stiffness are already in the descriptors as the F2 / F4 fabric tensors.)
"""
import os
# one BLAS thread per worker process: 64 processes x 64 OpenBLAS threads exceeds the per-user thread limit
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy import sparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from trussthermo.geometry import zheng_to_periodic  # noqa: E402

NN = 27
NEIG = 8
PHYS_NAMES = (["n_nodes", "n_struts", "coordination", "maxwell", "floppy_per_node", "selfstress_per_node"]
              + [f"stiff_eig{k}" for k in range(NEIG)] + [f"lap_eig{k}" for k in range(NEIG)])
IU = np.triu_indices(NN, 1)
_ADJ = _POS = None


def _init(adj, pos):
    global _ADJ, _POS
    _ADJ, _POS = adj, pos


def _spectrum(M, n_zero):
    """NEIG smallest eigenvalues above the n_zero exact zero modes, scaled by the mean eigenvalue."""
    w = np.linalg.eigvalsh(M)
    w = np.clip(w, 0, None)
    scale = w.mean() if w.mean() > 0 else 1.0
    tol = 1e-9 * w.max()
    nz = w[w > tol][:NEIG] / scale
    out = np.zeros(NEIG)
    out[:len(nz)] = nz
    return out, int((w <= tol).sum()) - n_zero


def phys_features(t):
    n, m = len(t.pos), len(t.edges)
    L = np.linalg.norm(t.d, axis=1)
    u = t.d / L[:, None]
    i, j = t.edges[:, 0], t.edges[:, 1]
    # rigidity matrix at the Gamma point (periodic fluctuation dofs): row e = -u at node i, +u at node j
    R = np.zeros((m, 3 * n))
    for a in range(3):
        np.add.at(R, (np.arange(m), 3 * i + a), -u[:, a])
        np.add.at(R, (np.arange(m), 3 * j + a), u[:, a])
    s = np.linalg.svd(R, compute_uv=False)
    rank = int((s > 1e-9 * s.max()).sum())
    floppy = 3 * n - 3 - rank          # internal mechanisms (3 rigid translations removed)
    selfstress = m - rank
    K = R.T @ (R / L[:, None])
    stiff_eig, _ = _spectrum(K, 3)
    B = np.zeros((m, n))
    B[np.arange(m), i] -= 1
    B[np.arange(m), j] += 1        # self-loops (i == j, strut to own periodic image) cancel, as in the network
    Lap = B.T @ (B / L[:, None])
    lap_eig, _ = _spectrum(Lap, 1)
    return np.concatenate([[n, m, 2 * m / n, m - 3 * n + 3, floppy / n, selfstress / n], stiff_eig, lap_eig])


def _work(k):
    a = _ADJ[k * NN:(k + 1) * NN].toarray()
    p = _POS[k * NN:(k + 1) * NN]
    t = zheng_to_periodic(a, p)
    sym = (a + a.T) > 0
    used = sym.any(1)
    raw = np.concatenate([sym[IU], p.ravel(), used]).astype(np.float32)
    return k, phys_features(t).astype(np.float32), raw


def n_workers():
    if "SLURM_CPUS_ON_NODE" in os.environ:
        return int(os.environ["SLURM_CPUS_ON_NODE"])
    return len(os.sched_getaffinity(0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.data, "features.npz")
    t0 = time.time()
    adj = sparse.load_npz(os.path.join(a.data, "adjacency-matrix.npz")).tocsr()
    pos = sparse.load_npz(os.path.join(a.data, "node-position.npz")).toarray()
    N = adj.shape[0] // NN
    phys = np.zeros((N, len(PHYS_NAMES)), np.float32)
    raw = np.zeros((N, len(IU[0]) + 3 * NN + NN), np.float32)
    W = a.workers or n_workers()
    with Pool(W, initializer=_init, initargs=(adj, pos)) as pool:
        for c, (k, f, r) in enumerate(pool.imap(_work, range(N), chunksize=256)):
            phys[k], raw[k] = f, r
            if (c + 1) % 100000 == 0:
                print(f"  {c + 1}/{N}  {time.time() - t0:.0f}s", flush=True)
    np.savez(out, phys=phys, phys_names=np.array(PHYS_NAMES), raw=raw)
    np.set_printoptions(precision=3, suppress=True, linewidth=160)
    print(f"done: {N} structures in {time.time() - t0:.0f}s with {W} workers -> {out}")
    print("phys percentiles 5/50/95 for (Z, maxwell, floppy/n, selfstress/n):")
    print(np.percentile(phys[:, 2:6], [5, 50, 95], axis=0))
    print(f"finite: {np.isfinite(phys).all() and np.isfinite(raw).all()}   raw width {raw.shape[1]}")


if __name__ == "__main__":
    main()
