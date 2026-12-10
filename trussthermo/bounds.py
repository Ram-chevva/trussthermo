"""Tensor cross-property bound for strut networks (no torch dependency).

For a pin-jointed network of one material,  eps:C:eps / E_s <= tr(eps kappa eps^T) / k_s  for every strain eps.
Proof: use the three temperature fields T (for unit gradients) as trial displacement u = eps T; the elongation of
a strut is n.eps.dT, and (n.eps.dT)^2 <= |eps dT|^2; summing with the strut weights gives the right-hand side.
Special cases: trace (eps = I) C_iijj <= tr kappa; direction a (eps = a a^T) C_aaaa <= kappa_aa, hence E_a <= kappa_aa;
shear (yz) C_44 <= (kappa_22 + kappa_33) / 4.
"""
import numpy as np
from scipy.linalg import eigh


def _voigt_basis():
    B = []
    for i in range(6):
        v, e = np.eye(6)[i], np.zeros((3, 3))
        e[0, 0], e[1, 1], e[2, 2] = v[:3]
        e[1, 2] = e[2, 1] = v[3] / 2
        e[0, 2] = e[2, 0] = v[4] / 2
        e[0, 1] = e[1, 0] = v[5] / 2
        B.append(e)
    return B


_VB = _voigt_basis()


def kappa_strain_matrix(k):
    """6x6 Voigt matrix M with v^T M v = tr(eps kappa eps^T) (engineering shear)."""
    M = np.array([[np.trace(a @ k @ b.T) for b in _VB] for a in _VB])
    return (M + M.T) / 2


def tensor_bound_ratio(C, k):
    """max over strains of (eps:C:eps) / tr(eps kappa eps^T) = largest generalized eigenvalue of (C, M)."""
    return float(eigh(C, kappa_strain_matrix(k), eigvals_only=True).max())
