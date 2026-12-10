"""Effective thermal conductivity of a periodic truss (resistor-network homogenization).

Each strut e is a 1D conductor with conductance G_e = k_s * A_e / L_e.
For an applied macroscopic temperature gradient g, the temperature drop along strut e is
    dT_e = g . d_e + (t_j - t_i)
where t is a periodic fluctuation field on the nodes. The fluctuation minimizes the
dissipated energy, which gives a graph-Laplacian system. The effective tensor is
    kappa_ij = (1/V) * sum_e G_e * dT_e^(i) * dT_e^(j)
where dT^(i) is the solution for g = e_i.

All quantities are dimensionless if k_s = 1 and lengths are in cell units, so the output
is kappa / k_s.
"""
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve


def _incidence(edges, n):
    m = len(edges)
    rows = np.repeat(np.arange(m), 2)
    cols = edges.reshape(-1)
    vals = np.tile([-1.0, 1.0], m)
    return coo_matrix((vals, (rows, cols)), shape=(m, n)).tocsr()


def conductivity(truss, area, k_s=1.0, return_fields=False):
    """Exact (network) effective conductivity tensor, shape (3, 3).

    area: scalar or (m,) array of strut cross-section areas.
    """
    n = len(truss.pos)
    L = truss.lengths
    G = k_s * np.broadcast_to(np.asarray(area, float), L.shape) / L
    B = _incidence(truss.edges, n)                  # (m, n)
    Gd = csr_matrix((G, (np.arange(len(G)), np.arange(len(G)))), shape=(len(G), len(G)))
    K = (B.T @ Gd @ B).tocsr()                      # graph Laplacian (n, n)
    rhs = -(B.T @ (G[:, None] * truss.d))           # (n, 3)

    # remove the constant null mode of every connected component by pinning one node each
    from scipy.sparse.csgraph import connected_components
    _, labels = connected_components(abs(K) > 0, directed=False)
    _, first = np.unique(labels, return_index=True)
    free = np.setdiff1d(np.arange(n), first)
    t = np.zeros((n, 3))
    if len(free) > 0:
        Kff = K[free][:, free].tocsc()
        sol = spsolve(Kff, rhs[free])
        t[free] = np.asarray(sol).reshape(len(free), 3)

    dT = truss.d + B @ t                            # (m, 3): column i = load case g=e_i
    kappa = (dT * G[:, None]).T @ dT / truss.volume
    kappa = 0.5 * (kappa + kappa.T)
    if return_fields:
        return kappa, dT, t
    return kappa


def conductivity_affine(truss, area, k_s=1.0):
    """Affine (Voigt-type upper bound) conductivity: no fluctuation field."""
    L = truss.lengths
    G = k_s * np.broadcast_to(np.asarray(area, float), L.shape) / L
    return (truss.d * G[:, None]).T @ truss.d / truss.volume


def stiffness_affine_stretch(truss, area, E_s=1.0):
    """Affine stretching-only stiffness tensor C_ijkl (3,3,3,3).

    C_ijkl = (1/V) sum_e E A / L^3 * d_i d_j d_k d_l.
    Its contraction C_ijkk equals (E_s/k_s) * conductivity_affine.
    """
    L = truss.lengths
    w = E_s * np.broadcast_to(np.asarray(area, float), L.shape) / L**3
    d = truss.d
    return np.einsum("e,ei,ej,ek,el->ijkl", w, d, d, d, d) / truss.volume


def voigt9_to_contraction(c9):
    """Zheng's 9-component Voigt vector (C11,C12,C13,C22,C23,C33,C44,C55,C66) -> C_iikk
    diagonal (3,), i.e. row sums of the normal block. Off-diagonals vanish (orthotropic)."""
    C11, C12, C13, C22, C23, C33 = c9[..., 0], c9[..., 1], c9[..., 2], c9[..., 3], c9[..., 4], c9[..., 5]
    return np.stack([C11 + C12 + C13, C12 + C22 + C23, C13 + C23 + C33], axis=-1)
