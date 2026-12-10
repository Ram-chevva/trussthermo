"""Regenerate a truss dataset following Zheng et al. (2023), Nat. Commun. 14, 7563.

Port of the authors' public generator (github.com/li-zhengz/UnifyingTrussDesignSpace,
dataGeneration/generation.py + main.py), rewritten to be fast and reproducible:

  Stage 1 (base library): pick one of four base lattices (SC, SC-split, BCC, FCC in the
      27-node octant), randomly rewire selected nodes to neighbours within r_max = sqrt(3)/2,
      repair degree-1 nodes, keep graphs that are connected and touch all six octant faces.
  Stage 2 (dataset): superimpose two random base graphs (union of edges), keep connected
      unions, then perturb node positions n_ptb times. Each node with struts moves with
      probability 1/2 within its own edge / face / body (so mirror symmetry and periodicity
      are preserved), using the authors' barycentric maps.

Node ordering follows nodesInit.csv (used by the authors' generator). The authors' decoder
(models/utils.py) hard-codes an ordering with x and y swapped; decoded VAE outputs must be
mapped with ptb2nodes below (or equivalently have x and y swapped).

Outputs the same files the authors' training code reads:
    adjacency-matrix.npz (N*27, 27), node-position.npz (N*27, 3), node-offset.npz (N*27, 3)
plus base-pair.npy (N, 2) recording which base graphs were combined.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .geometry import NODES_INIT

NN = 27
RMAX = np.sqrt(3) / 2 + 1e-6

# base lattices in the octant: name -> list of (i, j) node pairs
_BASE_EDGES = {}

# decoder (models/utils.py) degrees of freedom
# index lists for the node ordering of nodesInit.csv (as in the authors' dataGeneration/main.py).
# The authors' models/utils.py uses a node ordering with x and y swapped and matching lists.
X_EDGE, Y_EDGE, Z_EDGE = [1, 7, 19, 25], [3, 5, 21, 23], [9, 11, 15, 17]
XY_FACE, XZ_FACE, YZ_FACE = [4, 22], [10, 16], [12, 14]
BODY = [13]
DOF_NODES = X_EDGE + Y_EDGE + Z_EDGE + XY_FACE + XZ_FACE + YZ_FACE + BODY

# nodes the authors allow to be rewired, per base lattice (generation.py: moveTop)
_MOVE_IDS = {"bcc": [17], "sc": [1, 3, 5, 7, 9, 11, 17, 15, 19, 21, 23, 25],
             "sc_s": [17, 21, 25], "fcc": [14, 10, 22, 16, 12, 4]}

_TREE = cKDTree(NODES_INIT)
_NEIGH = [np.array(sorted(_TREE.query_ball_point(NODES_INIT[k], RMAX))) for k in range(NN)]


def load_base_lattices(base_dir):
    """Read the authors' base adjacency CSVs: sc/A.csv, sc/A_S.csv, bcc/A_S.csv, fcc/A_S.csv."""
    import os
    files = {"sc": "sc/A.csv", "sc_s": "sc/A_S.csv", "bcc": "bcc/A_S.csv", "fcc": "fcc/A_S.csv"}
    out = {}
    for k, f in files.items():
        a = np.loadtxt(os.path.join(base_dir, f), delimiter=",")
        out[k] = ((a + a.T) > 0).astype(np.int8)
    return out


def _sym(a):
    a = ((a + a.T) > 0).astype(np.int8)
    np.fill_diagonal(a, 0)
    return a


def rewire(adj, name, rng):
    """generation.py: moveTop - randomly rewire selected nodes, then repair degree-1 nodes."""
    a = adj.copy()
    for k in _MOVE_IDS[name]:
        if rng.integers(2):
            a[k, :] = 0
            a[:, k] = 0
            s = rng.choice(_NEIGH[k])
            a[k, s] = a[s, k] = 1
    np.fill_diagonal(a, 0)
    for _ in range(1000):
        bad = np.where(a.sum(0) == 1)[0]
        if len(bad) == 0:
            break
        for j in bad:
            s = rng.choice(_NEIGH[j])
            if rng.integers(2):
                a[j, s] = a[s, j] = 1
            else:
                a[j, :] = 0
                a[:, j] = 0
        np.fill_diagonal(a, 0)
    return _sym(a)


def is_valid(adj, nodes):
    """Connected (over nodes with struts) and touching all six faces of the octant."""
    used = np.where(adj.sum(0) > 0)[0]
    if len(used) == 0:
        return False
    sub = adj[np.ix_(used, used)]
    if connected_components(sparse.csr_matrix(sub), directed=False)[0] != 1:
        return False
    x = nodes[used]
    tol = 1e-9
    return bool((x.min(0) < tol).all() and (x.max(0) > 1 - tol).all())


def build_base_library(base, n_target, rng, max_tries=None):
    names = list(base.keys())
    lib, keys = [], set()
    tries = 0
    max_tries = max_tries or 50 * n_target
    while len(lib) < n_target and tries < max_tries:
        tries += 1
        name = names[rng.integers(len(names))]
        a = rewire(base[name], name, rng)
        if not is_valid(a, NODES_INIT):
            continue
        key = np.packbits(a[np.triu_indices(NN, 1)]).tobytes()
        if key in keys:
            continue
        keys.add(key)
        lib.append(a)
    return np.array(lib, dtype=np.int8)


def _bary2(s, t):
    N1, N2 = .25 * (1 - s) * (1 - t), .25 * (1 - s) * (1 + t)
    N3, N4 = .25 * (1 + s) * (1 + t), .25 * (1 + s) * (1 - t)
    return N1 + N2, N1 + N4   # m: (1,1,0,0), n: (1,0,0,1)


def _bary3(s, t, q):
    # trilinear shape functions of the authors' bary_coor3D reduce to these
    return (1 - s) / 2, (1 - t) / 2, (1 - q) / 2


def ptb2nodes(ptb):
    """Same map as the authors' decoder (models/utils.py: ptb2nodes)."""
    n = NODES_INIT.copy()
    for k in X_EDGE:
        n[k, 0] = ptb[k, 0] + .5
    for k in Y_EDGE:
        n[k, 1] = ptb[k, 1] + .5
    for k in Z_EDGE:
        n[k, 2] = ptb[k, 2] + .5
    for k in XY_FACE:
        n[k, 0], n[k, 1] = _bary2(ptb[k, 0], ptb[k, 1])
    for k in YZ_FACE:
        n[k, 1], n[k, 2] = _bary2(ptb[k, 1], ptb[k, 2])
    for k in XZ_FACE:
        n[k, 0], n[k, 2] = _bary2(ptb[k, 0], ptb[k, 2])
    for k in BODY:
        n[k] = _bary3(*ptb[k])
    return n


_FREE = {}
for _k in X_EDGE: _FREE[_k] = [0]            # noqa: E701
for _k in Y_EDGE: _FREE[_k] = [1]            # noqa: E701
for _k in Z_EDGE: _FREE[_k] = [2]            # noqa: E701
for _k in XY_FACE: _FREE[_k] = [0, 1]        # noqa: E701
for _k in YZ_FACE: _FREE[_k] = [1, 2]        # noqa: E701
for _k in XZ_FACE: _FREE[_k] = [0, 2]        # noqa: E701
for _k in BODY: _FREE[_k] = [0, 1, 2]        # noqa: E701


def random_offsets(adj, rng, dist=0.5):
    """main.py: ptbNodes - each strut-carrying DOF node moves with probability 1/2."""
    ptb = np.zeros((NN, 3))
    used = set(np.where(adj.sum(0) > 0)[0].tolist())
    for k in DOF_NODES:
        if k in used and rng.integers(2):
            f = _FREE[k]
            ptb[k, f] = rng.uniform(-dist, dist, len(f))
    return ptb


def generate_chunk(args):
    """Worker: produce structures from n_pairs random base pairs (n_ptb perturbations each)."""
    lib, n_pairs, n_ptb, seed = args
    rng = np.random.default_rng(seed)
    A, X, P, pairs = [], [], [], []
    made = 0
    attempts = 0
    while made < n_pairs and attempts < 20 * n_pairs:
        attempts += 1
        i, j = rng.integers(len(lib), size=2)
        a = _sym(lib[i] | lib[j])
        if not is_valid(a, NODES_INIT):
            continue
        made += 1
        for m in range(n_ptb):
            ptb = np.zeros((NN, 3)) if m == 0 else random_offsets(a, rng)
            x = ptb2nodes(ptb)
            if not is_valid(a, x):
                continue
            A.append(a)
            X.append(x)
            P.append(ptb)
            pairs.append((i, j))
    return (np.array(A, np.int8).reshape(-1, NN, NN), np.array(X).reshape(-1, NN, 3),
            np.array(P).reshape(-1, NN, 3), np.array(pairs, int).reshape(-1, 2))
