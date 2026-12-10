"""Validation of the periodic frame (beam-FE) stiffness solver.

Run:  python tests/test_stiffness.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from test_thermal import bcc, fcc, random_octant_truss, sc, supercell, zheng_base  # noqa: E402
from trussthermo.geometry import PeriodicTruss  # noqa: E402
from trussthermo.stiffness import (global_element_stiffness, radius_for_density,  # noqa: E402
                                   stiffness)
from trussthermo.thermal import stiffness_affine_stretch  # noqa: E402

NU = 0.3
G = 1 / (2 * (1 + NU))
KS = 6 * (1 + NU) / (7 + 6 * NU)
V6 = [(0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1)]


def to_voigt(C4):
    C = np.zeros((6, 6))
    for I, (i, j) in enumerate(V6):
        for J, (k, l) in enumerate(V6):
            C[I, J] = C4[i, j, k, l]
    return C


def rotate_voigt(C, R):
    """Rotate a Voigt stiffness (engineering shear) by R."""
    C4 = np.zeros((3, 3, 3, 3))
    for I, (i, j) in enumerate(V6):
        for J, (k, l) in enumerate(V6):
            for (a, b) in {(i, j), (j, i)}:
                for (c, d) in {(k, l), (l, k)}:
                    C4[a, b, c, d] = C[I, J]
    return to_voigt(np.einsum("ia,jb,kc,ld,abcd->ijkl", R, R, R, R, C4))


def test_element_rigid_body_modes():
    t = random_octant_truss(np.random.default_rng(2), p_edge=0.3)
    Ke = global_element_stiffness(t, 0.05)
    ranks = [np.linalg.matrix_rank(k, tol=1e-9 * np.abs(k).max()) for k in Ke]
    sym = max(np.abs(k - k.T).max() for k in Ke)
    eig_min = min(np.linalg.eigvalsh(k).min() / np.abs(k).max() for k in Ke)
    assert set(ranks) == {6} and sym < 1e-12 and eig_min > -1e-10
    return {"element rank (expect 6)": ranks[0], "max asymmetry": sym, "min eig / max": eig_min}


def test_sc_analytic():
    """Simple cubic frame, a = 1: C11 = E A, C12 = 0, C44 = 6 E I / (1 + phi)."""
    out = {}
    for beam in ["euler", "timoshenko"]:
        r = 0.08
        C = stiffness(sc(), r, nu=NU, beam=beam)
        A, I = np.pi * r**2, np.pi * r**4 / 4
        phi = 0.0 if beam == "euler" else 12 * I / (KS * G * A)
        C44 = 6 * I / (1 + phi)
        assert abs(C[0, 0] - A) / A < 1e-10, (beam, C[0, 0], A)
        assert abs(C[0, 1]) < 1e-10 * A
        assert abs(C[3, 3] - C44) / C44 < 1e-8, (beam, C[3, 3], C44)
        out[f"{beam}: C11/EA"] = C[0, 0] / A
        out[f"{beam}: C44/analytic"] = C[3, 3] / C44
    return out


def test_slender_limit_matches_affine_stretch():
    """Stretch-dominated octet/BCC-like lattices -> pin-jointed affine stiffness as r -> 0."""
    out = {}
    for name, t in [("FCC/octet", fcc()), ("Zheng-FCC", zheng_base("fcc"))]:
        errs = []
        for rho in [0.05, 0.01, 0.002]:
            r = radius_for_density(t, rho)
            C = stiffness(t, r, nu=NU)
            Ca = to_voigt(stiffness_affine_stretch(t, np.pi * r**2))
            errs.append(np.abs(C - Ca).max() / np.abs(Ca).max())
        # error should shrink roughly in proportion to rho (bending ~ r^4 vs stretching ~ r^2)
        assert errs[-1] < errs[0] and errs[-1] < 5e-3, (name, errs)
        out[name + " rel.err rho=.05/.01/.002"] = errs[-1]
        out[name + " ratio err(.05)/err(.002)"] = errs[0] / errs[-1]
    return out


def test_bcc_deviatoric_mode_is_bending():
    """BCC (all struts along body diagonals): pin-jointed affine stiffness has C11 = C12, so the
    deviatoric mode C11 - C12 is carried only by bending and must scale ~ rho^2 vs C11 ~ rho."""
    t = bcc()
    out = {}
    ratios = []
    for rho in [0.05, 0.01]:
        r = radius_for_density(t, rho)
        C = stiffness(t, r, nu=NU)
        Ca = to_voigt(stiffness_affine_stretch(t, np.pi * r**2))
        assert abs(Ca[0, 0] - Ca[0, 1]) < 1e-12 * Ca[0, 0]
        ratios.append((C[0, 0] - C[0, 1]) / C[0, 0])
        out[f"(C11-C12)/C11 rho={rho}"] = ratios[-1]
    assert ratios[1] < ratios[0] and 3.5 < ratios[0] / ratios[1] < 6.5   # ~ linear in rho
    out["ratio of the two (expect ~5)"] = ratios[0] / ratios[1]
    return out


def test_invariances_random():
    rng = np.random.default_rng(0)
    worst = {"supercell rel err": 0.0, "rotation rel err": 0.0, "min eig(C)/max": np.inf,
             "C<=C_affine-frame? (min eig diff)": np.inf}
    for _ in range(10):
        t = random_octant_truss(rng, p_edge=0.25)
        if len(t.edges) == 0:
            continue
        r = radius_for_density(t, 0.15)
        C = stiffness(t, r, nu=NU)
        s = supercell(t, 2)
        Cs = stiffness(s, r, nu=NU)
        worst["supercell rel err"] = max(worst["supercell rel err"], np.abs(Cs - C).max() / np.abs(C).max())
        R, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(R) < 0:
            R[:, 0] *= -1
        tr = PeriodicTruss(t.pos, t.edges, t.d @ R.T, t.period)
        Cr = stiffness(tr, r, nu=NU)
        worst["rotation rel err"] = max(worst["rotation rel err"],
                                        np.abs(Cr - rotate_voigt(C, R)).max() / np.abs(C).max())
        worst["min eig(C)/max"] = min(worst["min eig(C)/max"], np.linalg.eigvalsh(C).min() / np.abs(C).max())
    assert worst["supercell rel err"] < 1e-7
    assert worst["rotation rel err"] < 1e-7
    assert worst["min eig(C)/max"] > -1e-9
    worst.pop("C<=C_affine-frame? (min eig diff)")
    return worst


if __name__ == "__main__":
    tests = [test_element_rigid_body_modes, test_sc_analytic, test_slender_limit_matches_affine_stretch,
             test_bcc_deviatoric_mode_is_bending, test_invariances_random]
    ok = True
    for f in tests:
        try:
            res = f()
            print(f"PASS  {f.__name__}")
            for k, v in res.items():
                print(f"        {k:40s} {v:.6g}")
        except AssertionError as e:
            ok = False
            print(f"FAIL  {f.__name__}: {e}")
    print("\nALL PASSED" if ok else "\nSOME TESTS FAILED")
    sys.exit(0 if ok else 1)
