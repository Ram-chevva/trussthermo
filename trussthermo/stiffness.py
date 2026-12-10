"""Effective elastic stiffness of a periodic truss: rigid-jointed 3D frame homogenization.

Each strut is a straight beam with a solid circular section (radius r) and 6 DOF per node
(3 translations, 3 rotations). Timoshenko beams are used by default (struts at relative
density 0.15 are not slender); Euler-Bernoulli is available for comparison.

For a macroscopic strain eps, node translations are u = eps.x + u~ with periodic u~ and
periodic rotations theta. For strut e from node i to node j (vector d) the element end
displacements are [u~_i, th_i, u~_j + eps.d, th_j]. Minimizing the total strain energy over
(u~, theta) gives the homogenized Voigt stiffness
    C_IJ = (1/V) sum_e a_e^(I)T K_e a_e^(J)
with engineering shear strains (I = 4,5,6 -> yz, zx, xy). Output is C / E_s.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

VOIGT = [(0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1)]


def unit_strains():
    """Six Voigt unit strain tensors (engineering shear: gamma = 1 -> eps_ij = 1/2)."""
    out = []
    for I, (i, j) in enumerate(VOIGT):
        e = np.zeros((3, 3))
        if i == j:
            e[i, i] = 1.0
        else:
            e[i, j] = e[j, i] = 0.5
        out.append(e)
    return np.array(out)


def _local_axes(d):
    """Rotation matrices (m,3,3) whose rows are the local axes (e1 along the strut)."""
    L = np.linalg.norm(d, axis=1)
    e1 = d / L[:, None]
    ref = np.where(np.abs(e1[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
    e2 = np.cross(ref, e1)
    e2 /= np.linalg.norm(e2, axis=1)[:, None]
    e3 = np.cross(e1, e2)
    return np.stack([e1, e2, e3], axis=1)


def element_stiffness(L, r, E=1.0, nu=0.3, beam="timoshenko"):
    """Local 12x12 stiffness of circular-section beams, shape (m,12,12).

    Local DOF order: [u1 v1 w1 tx1 ty1 tz1  u2 v2 w2 tx2 ty2 tz2].
    """
    L = np.asarray(L, float)
    r = np.broadcast_to(np.asarray(r, float), L.shape)
    G = E / (2 * (1 + nu))
    A = np.pi * r**2
    I = np.pi * r**4 / 4
    J = 2 * I
    if beam == "timoshenko":
        ks = 6 * (1 + nu) / (7 + 6 * nu)           # shear coefficient, solid circle
        phi = 12 * E * I / (ks * G * A * L**2)
    else:
        phi = np.zeros_like(L)
    m = len(L)
    k = np.zeros((m, 12, 12))
    a = E * A / L
    t = G * J / L
    for (p, q) in [(0, 6)]:
        k[:, p, p] = k[:, q, q] = a
        k[:, p, q] = k[:, q, p] = -a
    for (p, q) in [(3, 9)]:
        k[:, p, p] = k[:, q, q] = t
        k[:, p, q] = k[:, q, p] = -t
    c = E * I / (L**3 * (1 + phi))
    # bending in local x-y plane: (v1, tz1, v2, tz2) = (1, 5, 7, 11)
    by = np.array([[12, 6, -12, 6], [6, 4, -6, 2], [-12, -6, 12, -6], [6, 2, -6, 4]], float)
    # bending in local x-z plane: (w1, ty1, w2, ty2) = (2, 4, 8, 10)
    bz = np.array([[12, -6, -12, -6], [-6, 4, 6, 2], [-12, 6, 12, 6], [-6, 2, 6, 4]], float)
    for idx, b in [((1, 5, 7, 11), by), ((2, 4, 8, 10), bz)]:
        for p in range(4):
            for q in range(4):
                lp = L if p in (1, 3) else 1.0
                lq = L if q in (1, 3) else 1.0
                val = b[p, q] * lp * lq
                if p in (1, 3) and q in (1, 3):     # rotation-rotation terms carry phi
                    val = (L**2) * ((4 + phi) if p == q else (2 - phi))
                k[:, idx[p], idx[q]] = c * val
    return k


def global_element_stiffness(truss, r, E=1.0, nu=0.3, beam="timoshenko"):
    L = truss.lengths
    kl = element_stiffness(L, r, E, nu, beam)
    R = _local_axes(truss.d)                          # (m,3,3)
    T = np.zeros((len(L), 12, 12))
    for b in range(4):
        T[:, 3 * b:3 * b + 3, 3 * b:3 * b + 3] = R
    return np.einsum("mpi,mpq,mqj->mij", T, kl, T)


def stiffness(truss, r, E=1.0, nu=0.3, beam="timoshenko", reg=1e-12):
    """Homogenized Voigt stiffness (6,6) of a periodic rigid-jointed frame."""
    n = len(truss.pos)
    m = len(truss.edges)
    Ke = global_element_stiffness(truss, r, E, nu, beam)          # (m,12,12)
    dof = np.concatenate([6 * truss.edges[:, :1] + np.arange(6), 6 * truss.edges[:, 1:2] + np.arange(6)], axis=1)
    rows = np.repeat(dof, 12, axis=1).ravel()
    cols = np.tile(dof, (1, 12)).ravel()
    K = coo_matrix((Ke.ravel(), (rows, cols)), shape=(6 * n, 6 * n)).tocsr()

    # imposed end displacement eps.d at the translational DOFs of node j (local indices 6..8)
    eps = unit_strains()                                            # (6,3,3)
    q = np.zeros((6, m, 12))
    q[:, :, 6:9] = np.einsum("Iab,mb->Ima", eps, truss.d)
    fe = -np.einsum("mij,Imj->Imi", Ke, q)                          # (6,m,12)
    F = np.zeros((6, 6 * n))
    for I in range(6):
        np.add.at(F[I], dof.ravel(), fe[I].ravel())

    # remove translational null modes: pin translations of one node per connected component
    e = truss.edges
    g = coo_matrix((np.ones(m), (e[:, 0], e[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    _, first = np.unique(lab, return_index=True)
    fixed = (6 * first[:, None] + np.arange(3)).ravel()
    free = np.setdiff1d(np.arange(6 * n), fixed)
    Kff = K[free][:, free]
    scale = Kff.diagonal().max()
    Kff = (Kff + reg * scale * _speye(len(free))).tocsc()
    U = np.zeros((6, 6 * n))
    sol = spsolve(Kff, F[:, free].T)
    U[:, free] = np.asarray(sol).reshape(len(free), 6).T

    a = U[:, dof] + q                                               # (6,m,12) full element displacements
    C = np.einsum("Imi,mij,Jmj->IJ", a, Ke, a) / truss.volume
    return 0.5 * (C + C.T)


def _speye(k):
    from scipy.sparse import identity
    return identity(k, format="csr")


def radius_for_density(truss, rho):
    """Uniform strut radius giving relative density rho (node overlap ignored)."""
    return np.sqrt(rho * truss.volume / (np.pi * truss.lengths.sum()))
