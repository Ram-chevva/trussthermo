"""Pack the labeled dataset into one file for ML training (run once, CPU node).

Inputs (in --data): adjacency-matrix.npz, node-position.npz, base-pair.npy, kappa.npz,
                    stiffness_rho{0.05,0.15,0.30}.npz
Output: graphs.npz with
    node_ptr, edge_ptr       (N+1,)      CSR offsets per structure
    edges                    (E, 2) int32 local node indices (one entry per strut)
    dvec                     (E, 3) float32 strut vectors (cell units, period 2)
    desc                     (N, D) float32 physics descriptors (trussthermo.features.DESC_NAMES)
    y                        (N, 30) float32 targets: kappa_ii/rho (3) then, for rho in (0.05, 0.15, 0.30),
                                       the 9 orthotropic stiffness components C/rho
                                       (C11 C12 C13 C22 C23 C33 C44 C55 C66)
    topo_id                  (N,) int64 id of the unique topology (perturbed copies share it)
    base_pair                (N, 2) base-library graphs combined by the generator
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
from trussthermo.features import DESC_NAMES, descriptors  # noqa: E402
from trussthermo.geometry import zheng_to_periodic  # noqa: E402

NN = 27
RHOS = ("0.05", "0.15", "0.30")
C9 = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2), (3, 3), (4, 4), (5, 5)]
_ADJ = _POS = None


def _init(adj, pos):
    global _ADJ, _POS
    _ADJ, _POS = adj, pos


def _pack(i):
    a = _ADJ[i * NN:(i + 1) * NN].toarray()
    t = zheng_to_periodic(a, _POS[i * NN:(i + 1) * NN])
    key = np.packbits(((a + a.T) > 0).ravel())
    return i, len(t.pos), t.edges.astype(np.int32), t.d.astype(np.float32), descriptors(t), key


def n_workers():
    if "SLURM_CPUS_ON_NODE" in os.environ:
        return int(os.environ["SLURM_CPUS_ON_NODE"])
    return len(os.sched_getaffinity(0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(args.data, "graphs.npz")
    t0 = time.time()

    adj = sparse.load_npz(os.path.join(args.data, "adjacency-matrix.npz")).tocsr()
    pos = sparse.load_npz(os.path.join(args.data, "node-position.npz")).toarray()
    N = adj.shape[0] // NN
    K = np.load(os.path.join(args.data, "kappa.npz"))
    ys = [np.einsum("nii->ni", K["kappa"]) / float(K["rho"])]
    for r in RHOS:
        S = np.load(os.path.join(args.data, f"stiffness_rho{r}.npz"))
        assert (S["idx"] == np.arange(N)).all()
        ys.append(np.stack([S["C"][:, a, b] for a, b in C9], axis=1) / float(r))
    y = np.concatenate(ys, axis=1).astype(np.float32)
    assert np.isfinite(y).all() and K["connected"].all()

    nn = np.zeros(N, np.int64)
    ne = np.zeros(N, np.int64)
    edges, dvec, desc = [None] * N, [None] * N, np.zeros((N, len(DESC_NAMES)), np.float32)
    keys = np.zeros((N, (NN * NN + 7) // 8), np.uint8)
    W = args.workers or n_workers()
    with Pool(W, initializer=_init, initargs=(adj, pos)) as pool:
        for i, n, e, d, ds, k in pool.imap(_pack, range(N), chunksize=512):
            nn[i], ne[i], edges[i], dvec[i], desc[i], keys[i] = n, len(e), e, d, ds, k
    node_ptr = np.concatenate([[0], np.cumsum(nn)])
    edge_ptr = np.concatenate([[0], np.cumsum(ne)])

    _, topo_id = np.unique(keys, axis=0, return_inverse=True)
    base_pair = np.load(os.path.join(args.data, "base-pair.npy"))

    np.savez(out, node_ptr=node_ptr, edge_ptr=edge_ptr, edges=np.concatenate(edges),
             dvec=np.concatenate(dvec), desc=desc, desc_names=np.array(DESC_NAMES), y=y,
             topo_id=topo_id.ravel(), base_pair=base_pair)
    print(f"packed {N} structures in {time.time() - t0:.0f}s -> {out}")
    print(f"nodes/structure: median {np.median(nn):.0f} max {nn.max()}   struts/structure: median "
          f"{np.median(ne):.0f} max {ne.max()}   unique topologies: {topo_id.max() + 1}")
    print(f"targets y: {y.shape}   descriptors: {desc.shape}   file size: {os.path.getsize(out) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
