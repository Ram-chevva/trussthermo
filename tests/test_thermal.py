"""Validation of the truss conductivity solver.

Run:  python tests/test_thermal.py      (prints a PASS/FAIL table)
  or: python -m pytest -q tests
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from trussthermo.geometry import (NODES_INIT, PeriodicTruss, is_connected,  # noqa: E402
                                  periodic_from_segments, strut_area, zheng_to_periodic)
from trussthermo.thermal import (conductivity, conductivity_affine,  # noqa: E402
                                 stiffness_affine_stretch)

HERE = os.path.dirname(os.path.abspath(__file__))
RHO = 0.15
TOL = 1e-10


def _segments(truss):
    return [(p, p + d) for p, d in zip(truss.pos[truss.edges[:, 0]], truss.d)]


def _from_vectors(basis, vectors, period=1.0):
    """Lattice with basis nodes and, for each basis node, strut vectors to neighbours."""
    segs = []
    for b, vs in zip(basis, vectors):
        for v in vs:
            segs.append((np.array(b, float), np.array(b, float) + np.array(v, float)))
    return periodic_from_segments(segs, period=np.full(3, period))


def sc():
    return _from_vectors([[0, 0, 0]], [[[1, 0, 0], [0, 1, 0], [0, 0, 1]]])


def bcc():
    v = [[sx * .5, sy * .5, sz * .5] for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)]
    return _from_vectors([[0, 0, 0]], [v])


def fcc():
    basis = [[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]]
    nn = [[sa * .5, sb * .5, 0] for sa in (1, -1) for sb in (1, -1)]
    nn += [[sa * .5, 0, sb * .5] for sa in (1, -1) for sb in (1, -1)]
    nn += [[0, sa * .5, sb * .5] for sa in (1, -1) for sb in (1, -1)]
    return _from_vectors(basis, [nn] * 4)


def zheng_base(name):
    """Zheng et al. base lattice (sc, bcc, fcc): the A_S adjacency shipped in trussthermo/base_lattices."""
    A = np.loadtxt(os.path.join(HERE, "..", "trussthermo", "base_lattices", name, "A_S.csv"), delimiter=",")
    return zheng_to_periodic(A, NODES_INIT)


def zigzag(h=0.3):
    # chain along x with a kinked node; conducts only along x
    segs = [(np.array([0., 0, 0]), np.array([.5, h, 0])),
            (np.array([.5, h, 0]), np.array([1., 0, 0]))]
    return periodic_from_segments(segs, period=np.ones(3))


def random_octant_truss(rng, p_edge=0.15, jitter=0.15):
    nodes = NODES_INIT.copy()
    interior = (nodes > 1e-9) & (nodes < 1 - 1e-9)
    nodes = nodes + interior * rng.uniform(-jitter, jitter, nodes.shape)
    n = len(nodes)
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if np.linalg.norm(nodes[i] - nodes[j]) <= np.sqrt(3) / 2 + 1e-6 and rng.random() < p_edge:
                A[i, j] = 1
    return zheng_to_periodic(A, nodes)


def supercell(truss, reps=2):
    segs = []
    for a in range(reps):
        for b in range(reps):
            for c in range(reps):
                shift = np.array([a, b, c]) * truss.period
                segs += [(p + shift, q + shift) for p, q in _segments(truss)]
    return periodic_from_segments(segs, period=truss.period * reps)


# ---------------------------------------------------------------- tests
def test_ideal_lattices_one_third_bound():
    out = {}
    for name, t in [("SC", sc()), ("BCC", bcc()), ("FCC/octet", fcc()),
                    ("Zheng-SC", zheng_base("sc")), ("Zheng-BCC", zheng_base("bcc")),
                    ("Zheng-FCC", zheng_base("fcc"))]:
        A = strut_area(t, RHO)
        k = conductivity(t, A)
        assert is_connected(t), name
        assert np.allclose(k, np.eye(3) * RHO / 3, atol=TOL), (name, k)
        assert np.allclose(k, conductivity_affine(t, A), atol=TOL), name
        out[name] = k[0, 0] / (RHO / 3)
    return out


def test_zigzag_nonaffine():
    t = zigzag(0.3)
    A = 1e-3
    k, ka = conductivity(t, A), conductivity_affine(t, A)
    L = t.lengths
    G = A / L
    exact_xx = 1.0 / (1 / G[0] + 1 / G[1])  # two struts in series over one period
    assert abs(k[0, 0] - exact_xx) < TOL
    assert abs(k[1, 1]) < TOL and abs(k[2, 2]) < TOL
    assert ka[1, 1] > 1e-6  # affine estimate is wrong here
    return {"kxx/exact": k[0, 0] / exact_xx, "kyy(network)": k[1, 1], "kyy(affine)": ka[1, 1]}


def test_series_struts_unequal_area():
    segs = [(np.array([0., 0, 0]), np.array([.3, 0, 0])),
            (np.array([.3, 0, 0]), np.array([1., 0, 0]))]
    t = periodic_from_segments(segs, period=np.ones(3))
    A = np.array([1e-3, 4e-3]) if t.edges[0, 0] == 0 else np.array([4e-3, 1e-3])
    k = conductivity(t, A)
    G = A / t.lengths
    exact = 1.0 / (1 / G[0] + 1 / G[1])
    assert abs(k[0, 0] - exact) < TOL
    return {"kxx/exact": k[0, 0] / exact}


def test_bounds_supercell_rotation_random():
    rng = np.random.default_rng(0)
    worst = {"affine-network min eig": np.inf, "supercell rel err": 0.0, "rotation rel err": 0.0,
             "energy-min violations": 0}
    for _ in range(25):
        t = random_octant_truss(rng)
        if len(t.edges) == 0:
            continue
        A = strut_area(t, RHO)
        k, dT, tf = conductivity(t, A, return_fields=True)
        ka = conductivity_affine(t, A)
        # network <= affine (Voigt bound)
        worst["affine-network min eig"] = min(worst["affine-network min eig"],
                                             np.linalg.eigvalsh(ka - k).min())
        # supercell invariance
        ks = conductivity(supercell(t, 2), A)
        worst["supercell rel err"] = max(worst["supercell rel err"],
                                         np.abs(ks - k).max() / max(np.abs(k).max(), 1e-12))
        # rotation covariance (rotate strut vectors)
        R, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        tr = PeriodicTruss(t.pos, t.edges, t.d @ R.T, t.period)
        kr = conductivity(tr, A)
        worst["rotation rel err"] = max(worst["rotation rel err"],
                                        np.abs(kr - R @ k @ R.T).max() / max(np.abs(k).max(), 1e-12))
        # the fluctuation field minimizes energy
        G = A / t.lengths
        from trussthermo.thermal import _incidence
        B = _incidence(t.edges, len(t.pos))
        e0 = (G * dT[:, 0] ** 2).sum()
        e1 = (G * (dT[:, 0] + B @ rng.normal(size=len(t.pos)) * 1e-3) ** 2).sum()
        worst["energy-min violations"] += int(e1 < e0 - 1e-14)
    assert worst["affine-network min eig"] > -1e-12
    assert worst["supercell rel err"] < 1e-8
    assert worst["rotation rel err"] < 1e-8
    assert worst["energy-min violations"] == 0
    return worst


def test_affine_identity_kappa_vs_Ckk():
    rng = np.random.default_rng(1)
    t = random_octant_truss(rng, p_edge=0.3)
    A = strut_area(t, RHO)
    C = stiffness_affine_stretch(t, A, E_s=1.0)
    ka = conductivity_affine(t, A, k_s=1.0)
    err = np.abs(np.einsum("ijkk->ij", C) - ka).max()
    assert err < 1e-12
    return {"max |C_ijkk - kappa_aff|": err}


if __name__ == "__main__":
    tests = [test_ideal_lattices_one_third_bound, test_zigzag_nonaffine,
             test_series_struts_unequal_area, test_bounds_supercell_rotation_random,
             test_affine_identity_kappa_vs_Ckk]
    ok = True
    for f in tests:
        try:
            res = f()
            print(f"PASS  {f.__name__}")
            for k, v in res.items():
                print(f"        {k:28s} {v:.6g}")
        except AssertionError as e:
            ok = False
            print(f"FAIL  {f.__name__}: {e}")
    print("\nALL PASSED" if ok else "\nSOME TESTS FAILED")
    sys.exit(0 if ok else 1)
