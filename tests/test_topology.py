"""3D-spanning check of tiled trusses (trussthermo.topology) and its agreement with the conductivity tensor.

Run:  python tests/test_topology.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from test_thermal import random_octant_truss, zheng_base  # noqa: E402
from trussthermo.geometry import NODES_INIT, PeriodicTruss, is_connected, zheng_to_periodic  # noqa: E402
from trussthermo.lattices import standard_lattices  # noqa: E402
from trussthermo.thermal import conductivity  # noqa: E402
from trussthermo.topology import lift_topology  # noqa: E402

PER = np.array([2.0, 2.0, 2.0])


def one_node(*vectors):
    v = np.array(vectors, float)
    return PeriodicTruss(np.zeros((1, 3)), np.zeros((len(v), 2), int), v, PER)


def test_known():
    for name, t in standard_lattices().items():
        assert lift_topology(t) == (3, 1), name
    for name in ("sc", "bcc", "fcc"):
        assert lift_topology(zheng_base(name)) == (3, 1), name
    assert lift_topology(one_node([0, 0, 2])) == (1, 0)                          # rods along z
    assert lift_topology(one_node([0, 2, 0], [0, 0, 2], [0, 2, 2])) == (2, 0)    # sheets normal to x
    assert lift_topology(one_node([4, 0, 0], [0, 2, 0], [0, 0, 2])) == (3, 2)    # doubled period along x
    assert lift_topology(one_node([2, 2, 0], [0, 2, 2], [2, 0, 2])) == (3, 2)    # face diagonals: 2 copies
    A = np.zeros((27, 27))
    A[0, 18] = 1                                                                  # octant strut along z
    assert lift_topology(zheng_to_periodic(A, NODES_INIT))[0] == 1
    print("known lattices: ok")


def test_agrees_with_conductivity(n=2400, seed=1):
    rng = np.random.default_rng(seed)
    gap_lo, gap_hi, counts = np.inf, 0.0, {}
    for p in np.repeat([0.02, 0.03, 0.05, 0.08, 0.12, 0.2], n // 6):
        t = random_octant_truss(rng, p_edge=p)
        if len(t.edges) == 0 or not is_connected(t):
            continue
        rank, _ = lift_topology(t)
        a = 0.01
        kmin = np.linalg.eigvalsh(conductivity(t, a)).min() / (a * t.lengths.sum() / t.volume)
        counts[rank] = counts.get(rank, 0) + 1
        if rank == 3:
            gap_lo = min(gap_lo, kmin)
        else:
            gap_hi = max(gap_hi, kmin)
    assert gap_lo > 1e-3 and gap_hi < 1e-12, (gap_lo, gap_hi)
    print(f"rank vs conductivity on {sum(counts.values())} connected random trusses {counts}: "
          f"min eig(kappa)/rho spanning {gap_lo:.3g}, non-spanning {gap_hi:.1e}: ok")


if __name__ == "__main__":
    test_known()
    test_agrees_with_conductivity()
