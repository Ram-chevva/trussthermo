"""Graph packing and physics descriptors for ML surrogates.

For each truss (periodic cell) we store
    nodes: count n; edges: (i, j) local indices and strut vector d (undirected, one entry per strut)
and a descriptor vector used by the baseline model and optionally by GNN readouts.
"""
import numpy as np

DESC_NAMES = (
    ["n_nodes", "n_struts", "struts_per_node", "sumL", "meanL", "stdL", "minL", "maxL",
     "deg_mean", "deg_min", "deg_max", "frac_deg2", "frac_deg_ge6"]
    + [f"F2_{a}" for a in ("11", "22", "33")]
    + [f"F4_{a}" for a in ("1111", "2222", "3333", "1122", "1133", "2233")]
    + ["imbalance_mean", "imbalance_max", "frac_unbalanced"]
)


def node_degrees(n, edges):
    deg = np.zeros(n, int)
    np.add.at(deg, edges[:, 0], 1)
    np.add.at(deg, edges[:, 1], 1)
    return deg


def node_imbalance(n, edges, d):
    """|sum of incident L*n| / sum of incident L per node (0 = locally balanced -> affine-like)."""
    L = np.linalg.norm(d, axis=1)
    s = np.zeros((n, 3))
    w = np.zeros(n)
    np.add.at(s, edges[:, 0], d)            # L*n = d for struts leaving i
    np.add.at(s, edges[:, 1], -d)           # and -d for struts arriving at j
    np.add.at(w, edges[:, 0], L)
    np.add.at(w, edges[:, 1], L)
    return np.linalg.norm(s, axis=1) / np.maximum(w, 1e-12)


def descriptors(truss):
    n = len(truss.pos)
    e = truss.edges
    d = truss.d
    L = np.linalg.norm(d, axis=1)
    nv = d / L[:, None]
    deg = node_degrees(n, e)
    sL = L.sum()
    F2 = (L[:, None] * nv**2).sum(0) / sL
    n2 = nv**2
    F4 = np.array([(L * n2[:, 0] ** 2).sum(), (L * n2[:, 1] ** 2).sum(), (L * n2[:, 2] ** 2).sum(),
                   (L * n2[:, 0] * n2[:, 1]).sum(), (L * n2[:, 0] * n2[:, 2]).sum(),
                   (L * n2[:, 1] * n2[:, 2]).sum()]) / sL
    imb = node_imbalance(n, e, d)
    return np.concatenate([
        [n, len(e), len(e) / n, sL, L.mean(), L.std(), L.min(), L.max(),
         deg.mean(), deg.min(), deg.max(), (deg == 2).mean(), (deg >= 6).mean()],
        F2, F4, [imb.mean(), imb.max(), (imb > 1e-6).mean()],
    ]).astype(np.float32)
