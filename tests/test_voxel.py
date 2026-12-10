"""Checks for the voxel-FE homogenization (run: python -W error tests/test_voxel.py)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from trussthermo import voxel  # noqa: E402
from trussthermo.geometry import PeriodicTruss  # noqa: E402
from trussthermo.stiffness import stiffness  # noqa: E402
from trussthermo.thermal import conductivity  # noqa: E402


def iso_D(nu):
    lam, mu = nu / ((1 + nu) * (1 - 2 * nu)), 1 / (2 * (1 + nu))
    D = np.zeros((6, 6)); D[:3, :3] = lam; D[np.arange(3), np.arange(3)] += 2 * mu; D[3:, 3:] = np.eye(3) * mu
    return D


def test_full_solid():
    n = 6
    conn, nnode, dropped = voxel._mesh(np.ones((n, n, n), bool))
    Kt, Ke = voxel._element_matrices(0.3)
    h = 2 / n
    x = voxel.OFF * h
    k, _ = voxel._solve_homog(conn, nnode, Kt * h, 1, np.array([x @ g for g in np.eye(3)]), 8.0, 1e-10)
    C, _ = voxel._solve_homog(conn, nnode, Ke * h, 3,
                              np.array([(x @ e.T).ravel() for e in voxel.unit_strains()]), 8.0, 1e-10)
    assert np.allclose(k, np.eye(3), atol=1e-8), k
    assert np.allclose(C, iso_D(0.3), atol=1e-8), C
    print("full solid -> kappa = I, C = isotropic D: ok")


def test_isolated_rod():
    # one periodic rod along x: a voxel prism; exact kappa_xx = C11 = solid fraction, rest ~ 0
    t = PeriodicTruss(np.zeros((1, 3)), np.array([[0, 0]]), np.array([[2.0, 0, 0]]), np.array([2.0, 2, 2]))
    out = voxel.homogenize(t, 0.3, 24)
    f = out["rho_vox"]
    k, C = out["kappa"], out["C"]
    assert abs(k[0, 0] - f) < 1e-7 and abs(k[1, 1]) < 1e-7 and abs(k[2, 2]) < 1e-7, k
    assert abs(C[0, 0] - f) < 1e-6 * f and np.abs(C[1:3, 1:3]).max() < 1e-6, C
    print(f"isolated rod: kappa_xx = C11 = solid fraction {f:.5f}: ok  (residuals {out['res_kappa']:.1e}, {out['res_C']:.1e})")


def test_sc_vs_network():
    t = PeriodicTruss(np.zeros((1, 3)), np.zeros((3, 2), int), np.eye(3) * 2.0, np.array([2.0, 2, 2]))
    r = 0.1
    out = voxel.homogenize(t, r, 64)
    A = np.pi * r * r
    kn = conductivity(t, np.full(3, A))
    Cb = stiffness(t, r)
    print(f"SC r={r}: rho nominal {3 * A * 2 / 8:.4f} voxel {out['rho_vox']:.4f}")
    print(f"  kappa_xx voxel {out['kappa'][0, 0]:.5f}  network {kn[0, 0]:.5f}   C11 voxel {out['C'][0, 0]:.5f} "
          f"beam {Cb[0, 0]:.5f}   C44 voxel {out['C'][3, 3]:.6f} beam {Cb[3, 3]:.6f}")
    assert np.allclose(out["kappa"], out["kappa"][0, 0] * np.eye(3), atol=1e-6)
    assert abs(out["kappa"][0, 0] / kn[0, 0] - 1) < 0.1


if __name__ == "__main__":
    test_full_solid()
    test_isolated_rod()
    test_sc_vs_network()
    print("ALL PASSED")
