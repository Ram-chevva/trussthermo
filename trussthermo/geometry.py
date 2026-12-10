"""Truss geometry: convert Zheng et al. (2023) octant graphs into a full periodic cell.

Zheng et al. store each truss as a 27x27 adjacency matrix plus 27 node positions inside
the octant [0,1]^3. The full unit cell is obtained by mirroring the octant across the
planes x=0, y=0, z=0, giving the cell [-1,1]^3 with period 2 in each direction.

A periodic truss here is described by
    pos   : (n, 3) node positions inside the cell (one representative per periodic node)
    edges : (m, 2) node indices (i, j)
    d     : (m, 3) strut vectors from node i to node j (may cross the cell boundary)
    period: (3,) cell lengths
"""
import os
from dataclasses import dataclass

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
NODES_INIT = np.loadtxt(os.path.join(_HERE, "nodesInit.csv"), delimiter=",")
_GRID = 1e-7   # positional tolerance for identifying nodes (cell units)


@dataclass
class PeriodicTruss:
    pos: np.ndarray
    edges: np.ndarray
    d: np.ndarray
    period: np.ndarray

    @property
    def lengths(self):
        return np.linalg.norm(self.d, axis=1)

    @property
    def volume(self):
        return float(np.prod(self.period))


def octant_edges(adj, nodes):
    """Return a list of (p, q) endpoint pairs for the struts of one octant graph."""
    a = np.asarray(adj)
    a = ((a + a.T) > 0)
    i, j = np.nonzero(np.triu(a, k=1))
    return [(nodes[p], nodes[q]) for p, q in zip(i, j)]


def mirror_octant(pairs):
    """Reflect octant struts across x=0, y=0, z=0 to fill [-1,1]^3."""
    out = []
    for sx in (1, -1):
        for sy in (1, -1):
            for sz in (1, -1):
                s = np.array([sx, sy, sz], dtype=float)
                for p, q in pairs:
                    out.append((p * s, q * s))
    return out


def periodic_from_segments(segments, period):
    """Build a deduplicated periodic truss from explicit segments in the cell.

    Nodes on opposite faces (e.g. x=+L/2 and x=-L/2) are identified. Struts that are
    periodic copies of each other (e.g. a strut lying on the x=+L/2 face and its image on
    the x=-L/2 face) are counted once.
    """
    period = np.asarray(period, dtype=float)
    lo = -period / 2.0
    # integer grid keys avoid float-rounding mismatches between periodic copies
    nper = np.round(period / _GRID).astype(np.int64)

    key_to_id, pos = {}, []

    def snap(p):
        return np.round((np.asarray(p, float) - lo) / _GRID).astype(np.int64)

    def node_id(ip):
        ip = ip % nper                                   # +L/2 maps to -L/2
        k = tuple(ip.tolist())
        if k not in key_to_id:
            key_to_id[k] = len(pos)
            pos.append(lo + ip * _GRID)
        return key_to_id[k]

    seen, edges, dvec = set(), [], []
    for p, q in segments:
        ip, iq = snap(p), snap(q)       # snap endpoints first so pos_i + d == pos_j exactly
        idv = iq - ip
        if not idv.any():
            continue
        i, j = node_id(ip), node_id(iq)
        # canonical orientation so that (i,j,d) and (j,i,-d) are the same strut
        if (i, tuple(idv)) > (j, tuple(-idv)):
            i, j, idv = j, i, -idv
        key = (i, j, tuple(idv.tolist()))
        if key in seen:
            continue
        seen.add(key)
        edges.append((i, j))
        dvec.append(idv * _GRID)
    return PeriodicTruss(np.array(pos), np.array(edges, dtype=int).reshape(-1, 2),
                         np.array(dvec, dtype=float).reshape(-1, 3), period)


def zheng_to_periodic(adj, nodes):
    """Convert one Zheng (adjacency 27x27, nodes 27x3 in [0,1]^3) truss to a periodic truss."""
    segs = mirror_octant(octant_edges(adj, nodes))
    return periodic_from_segments(segs, period=np.array([2.0, 2.0, 2.0]))


def strut_area(truss, rel_density):
    """Uniform strut cross-section that gives the requested relative density.

    Simple estimate rho = A * sum(L) / V (node overlap ignored).
    """
    return rel_density * truss.volume / truss.lengths.sum()


def is_connected(truss):
    """True if the periodic graph is a single connected component."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(truss.pos)
    e = truss.edges
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    return connected_components(g, directed=False)[0] == 1
