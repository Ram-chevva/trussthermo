"""Beam-FE (rigid-jointed Timoshenko frame) stiffness labels for a Zheng-format truss dataset.

Example:
    python scripts/label_stiffness.py --data data/gen1M \
        --out data/gen1M/stiffness_rho0.15.npz --rho 0.15

Output per structure: C (6,6) Voigt stiffness / E_s (engineering shear), radius r.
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
from trussthermo.stiffness import radius_for_density, stiffness  # noqa: E402

NN = 27
_ADJ = _POS = None
_RHO, _NU, _BEAM = 0.15, 0.3, "timoshenko"


def _init(adj, pos, rho, nu, beam):
    global _ADJ, _POS, _RHO, _NU, _BEAM
    _ADJ, _POS, _RHO, _NU, _BEAM = adj, pos, rho, nu, beam


def _label(i):
    t = zheng_to_periodic(_ADJ[i * NN:(i + 1) * NN].toarray(), _POS[i * NN:(i + 1) * NN])
    if len(t.edges) == 0:
        return i, np.full((6, 6), np.nan), np.nan
    r = radius_for_density(t, _RHO)
    return i, stiffness(t, r, nu=_NU, beam=_BEAM), r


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
    ap.add_argument("--nu", type=float, default=0.3)
    ap.add_argument("--beam", choices=["timoshenko", "euler"], default="timoshenko")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    t0 = time.time()
    adj = sparse.load_npz(os.path.join(args.data, "adjacency-matrix.npz")).tocsr()
    pos = sparse.load_npz(os.path.join(args.data, "node-position.npz")).toarray()
    N = adj.shape[0] // NN
    stop = N if args.stop is None else min(args.stop, N)
    idx = np.arange(args.start, stop)
    W = args.workers or n_workers()
    print(f"structures: {len(idx)}  rho={args.rho}  beam={args.beam}  nu={args.nu}  workers: {W}", flush=True)

    C = np.full((len(idx), 6, 6), np.nan)
    rad = np.full(len(idx), np.nan)
    t1 = time.time()
    with Pool(W, initializer=_init, initargs=(adj, pos, args.rho, args.nu, args.beam)) as pool:
        for c, (i, Ci, r) in enumerate(pool.imap(_label, idx, chunksize=256)):
            C[i - args.start], rad[i - args.start] = Ci, r
            if (c + 1) % 100000 == 0:
                el = time.time() - t1
                print(f"  {c + 1}/{len(idx)}  {el:.0f}s  eta {el / (c + 1) * (len(idx) - c - 1):.0f}s", flush=True)
    np.savez_compressed(args.out, idx=idx, C=C, r=rad, rho=args.rho, nu=args.nu, beam=args.beam)

    ok = np.isfinite(C).all(axis=(1, 2))
    ev = np.linalg.eigvalsh(C[ok])
    offd = np.abs(C[ok][:, :3, 3:]).max() / np.abs(C[ok]).max()
    q = lambda a: np.percentile(a, [1, 25, 50, 75, 99])  # noqa: E731
    np.set_printoptions(precision=4, suppress=False)
    print(f"\ndone in {time.time() - t1:.1f}s -> {args.out}")
    print(f"finite: {ok.sum()}/{len(idx)}   positive definite: {(ev[:, 0] > 0).sum()}   "
          f"max |normal-shear coupling|/max: {offd:.1e} (orthotropic -> ~0)")
    print("percentiles          1%        25%       50%       75%       99%")
    print("C11/rho          ", q(C[ok][:, 0, 0] / args.rho))
    print("C44/rho          ", q(C[ok][:, 3, 3] / args.rho))
    print("min eig(C)/rho   ", q(ev[:, 0] / args.rho))


if __name__ == "__main__":
    main()
