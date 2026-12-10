"""Compute conductivity labels for the Zheng et al. (2023) truss dataset.

Expected files in --data (names used by the authors' code):
    adjacency-matrix.npz   sparse, shape (N*27, 27)
    node-position.npz      sparse, shape (N*27, 3), positions in the octant [0,1]^3
    stiffness-vec.csv      (N, 9): C11 C12 C13 C22 C23 C33 C44 C55 C66

Outputs one .npz with, per structure:
    kappa      (3,3)  network conductivity / k_s           (exact for the strut network)
    kappa_aff  (3,3)  affine estimate / k_s                 (upper bound)
    Caff9      (9,)   affine stretching stiffness / E_s, same Voigt order as the dataset
    C9         (9,)   dataset stiffness (copied)
    sumL, n_nodes, n_edges, connected

Example:
    python scripts/label_kappa.py --data /path/to/data --out kappa_pilot.npz --stop 10000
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
from trussthermo.geometry import is_connected, strut_area, zheng_to_periodic  # noqa: E402
from trussthermo.thermal import (conductivity, conductivity_affine,  # noqa: E402
                                 stiffness_affine_stretch)

NN = 27
VOIGT9 = [(0, 0, 0, 0), (0, 0, 1, 1), (0, 0, 2, 2), (1, 1, 1, 1), (1, 1, 2, 2),
          (2, 2, 2, 2), (1, 2, 1, 2), (2, 0, 2, 0), (0, 1, 0, 1)]

_ADJ = _POS = None
_RHO = 0.15


def _init(adj, pos, rho):
    global _ADJ, _POS, _RHO
    _ADJ, _POS, _RHO = adj, pos, rho


def _label(i):
    a = _ADJ[i * NN:(i + 1) * NN].toarray()
    x = _POS[i * NN:(i + 1) * NN]
    t = zheng_to_periodic(a, x)
    out = np.full(27, np.nan)
    if len(t.edges) == 0:
        return i, out, 0.0, 0, 0, False
    A = strut_area(t, _RHO)
    k = conductivity(t, A)
    ka = conductivity_affine(t, A)
    C = stiffness_affine_stretch(t, A)
    caff9 = np.array([C[p] for p in VOIGT9])
    vec = np.concatenate([k.ravel(), ka.ravel(), caff9])
    return i, vec, t.lengths.sum(), len(t.pos), len(t.edges), bool(is_connected(t))


def n_workers():
    if "SLURM_CPUS_ON_NODE" in os.environ:
        return int(os.environ["SLURM_CPUS_ON_NODE"])
    return len(os.sched_getaffinity(0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument("--rho", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    t0 = time.time()
    adj = sparse.load_npz(os.path.join(args.data, "adjacency-matrix.npz")).tocsr()
    pos = sparse.load_npz(os.path.join(args.data, "node-position.npz")).toarray()
    N = adj.shape[0] // NN
    cfile = os.path.join(args.data, "stiffness-vec.csv")
    has_C = os.path.exists(cfile)
    C9 = np.loadtxt(cfile, delimiter=",", ndmin=2) if has_C else np.full((N, 9), np.nan)
    stop = N if args.stop is None else min(args.stop, N)
    idx = np.arange(args.start, stop)
    W = args.workers or n_workers()
    print(f"structures in file: {N}  labeling: {len(idx)}  workers: {W}  "
          f"(load {time.time() - t0:.1f}s)", flush=True)

    vec = np.full((len(idx), 27), np.nan)
    sumL = np.zeros(len(idx)); nn = np.zeros(len(idx), int); ne = np.zeros(len(idx), int)
    conn = np.zeros(len(idx), bool)
    t1 = time.time()
    with Pool(W, initializer=_init, initargs=(adj, pos, args.rho)) as pool:
        for c, (i, v, s, a, b, ok) in enumerate(pool.imap(_label, idx, chunksize=256)):
            j = i - args.start
            vec[j], sumL[j], nn[j], ne[j], conn[j] = v, s, a, b, ok
            if (c + 1) % 50000 == 0:
                el = time.time() - t1
                print(f"  {c + 1}/{len(idx)}  {el:.0f}s  eta {el / (c + 1) * (len(idx) - c - 1):.0f}s",
                      flush=True)

    kappa = vec[:, :9].reshape(-1, 3, 3)
    kappa_aff = vec[:, 9:18].reshape(-1, 3, 3)
    caff9 = vec[:, 18:27]
    np.savez_compressed(args.out, idx=idx, kappa=kappa, kappa_aff=kappa_aff, Caff9=caff9,
                        C9=C9[idx], sumL=sumL, n_nodes=nn, n_edges=ne, connected=conn,
                        rho=args.rho)

    # ---------------- summary (printed so no second window is needed)
    ok = conn & np.isfinite(kappa).all(axis=(1, 2))
    kd = np.einsum("nii->ni", kappa[ok])
    kad = np.einsum("nii->ni", kappa_aff[ok])
    c9 = C9[idx][ok]
    ckk = np.stack([c9[:, 0] + c9[:, 1] + c9[:, 2], c9[:, 1] + c9[:, 3] + c9[:, 4],
                    c9[:, 2] + c9[:, 4] + c9[:, 5]], axis=1)
    offd = np.abs(kappa[ok] - np.einsum("nii->ni", kappa[ok])[:, :, None] * np.eye(3)).max(axis=(1, 2))
    q = lambda a: np.percentile(a, [1, 25, 50, 75, 99])  # noqa: E731
    np.set_printoptions(precision=4, suppress=True)
    print(f"\ndone in {time.time() - t1:.1f}s -> {args.out}")
    print(f"connected & finite: {ok.sum()} / {len(idx)}")
    print(f"max |off-diagonal kappa| (expect ~0, orthotropic): {offd.max():.2e}")
    print("percentiles               1%      25%     50%     75%     99%")
    print("trace(kappa)/rho        ", q(kd.sum(1) / args.rho), "(affine limit = 1)")
    print("kappa/kappa_aff (diag)  ", q((kd / kad).ravel()), "(1 = affine exact)")
    if has_C:
        print("dataset C9 / Caff9 (C11)", q(c9[:, 0] / caff9[ok][:, 0]))
        print("kappa_ii / Ckk_ii (data)", q((kd / ckk).ravel()), "(identity predicts 1 if C,kappa both /E_s,/k_s)")
    else:
        print("no stiffness-vec.csv: stiffness comparison skipped")
    print(f"n_nodes median {np.median(nn[ok]):.0f}  n_edges median {np.median(ne[ok]):.0f}")


if __name__ == "__main__":
    main()
