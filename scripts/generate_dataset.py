"""Regenerate a Zheng-style truss dataset (see trussthermo/generate.py).

Example (whole node):
    python scripts/generate_dataset.py --out data/gen1M --n-total 1000000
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

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from trussthermo.generate import (NN, build_base_library, generate_chunk,  # noqa: E402
                                  load_base_lattices)


def n_workers():
    if "SLURM_CPUS_ON_NODE" in os.environ:
        return int(os.environ["SLURM_CPUS_ON_NODE"])
    return len(os.sched_getaffinity(0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-total", type=int, default=1_000_000)
    ap.add_argument("--n-ptb", type=int, default=20, help="perturbations per base pair (first is unperturbed)")
    ap.add_argument("--n-base", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    W = args.workers or n_workers()
    t0 = time.time()

    base = load_base_lattices(os.path.join(ROOT, "trussthermo", "base_lattices"))
    rng = np.random.default_rng(args.seed)
    lib = build_base_library(base, args.n_base, rng)
    print(f"base library: {len(lib)} unique valid graphs ({time.time() - t0:.1f}s)", flush=True)

    n_pairs = int(np.ceil(args.n_total / args.n_ptb))
    per = int(np.ceil(n_pairs / (4 * W)))
    jobs = [(lib, per, args.n_ptb, args.seed * 100003 + k) for k in range(int(np.ceil(n_pairs / per)))]
    A, X, P, pairs = [], [], [], []
    with Pool(W) as pool:
        for a, x, p, pr in pool.imap(generate_chunk, jobs):
            A.append(a); X.append(x); P.append(p); pairs.append(pr)  # noqa: E702
    A = np.concatenate(A)[: args.n_total]
    X = np.concatenate(X)[: args.n_total]
    P = np.concatenate(P)[: args.n_total]
    pairs = np.concatenate(pairs)[: args.n_total]
    N = len(A)

    sparse.save_npz(os.path.join(args.out, "adjacency-matrix.npz"), sparse.csr_matrix(A.reshape(N * NN, NN)))
    sparse.save_npz(os.path.join(args.out, "node-position.npz"), sparse.csr_matrix(X.reshape(N * NN, 3)))
    sparse.save_npz(os.path.join(args.out, "node-offset.npz"), sparse.csr_matrix(P.reshape(N * NN, 3)))
    np.save(os.path.join(args.out, "base-pair.npy"), pairs)
    np.save(os.path.join(args.out, "base-library.npy"), lib)

    ne = A.reshape(N, -1).sum(1) // 2
    uniq_top = len(np.unique(np.packbits(A.reshape(N, -1), axis=1), axis=0))
    print(f"\nwrote {N} structures to {args.out} in {time.time() - t0:.1f}s")
    print(f"unique topologies: {uniq_top}   octant struts: min {ne.min()} median {int(np.median(ne))} max {ne.max()}")
    print(f"fraction with perturbed nodes: {(np.abs(P).reshape(N, -1).max(1) > 0).mean():.3f}")


if __name__ == "__main__":
    main()
