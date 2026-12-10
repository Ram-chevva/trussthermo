"""Full-3D check of the strut-level labels: voxelized solid lattice + periodic hexahedral FE.

The truss is turned into a real solid: every strut is a capsule (cylinder of radius r with
spherical end caps) around its axis, so material at the nodes is counted once, the way a
printed lattice is. The periodic cell [-1,1]^3 is split into n^3 voxels; voxels whose centre
lies inside any capsule are solid (material k_s = 1, E_s = 1, nu), void voxels are removed.

Each solid voxel is an 8-node trilinear hexahedron. With macroscopic gradient G (or strain eps)
the field is affine + periodic fluctuation; the fluctuation solves K t = -K a, and
    kappa_ij = (1/V) sum_e (a_i + t_i)_e^T K_e (a_j + t_j)_e          (same for C_IJ)
which is the standard energy-based periodic homogenization. Solves use smoothed-aggregation
AMG preconditioned CG (pyamg). Only the largest connected solid cluster is kept (isolated
voxel islands carry no load or heat and would make K singular); the dropped fraction is reported.
"""
import itertools

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .stiffness import unit_strains

OFF = np.array(list(itertools.product((0, 1), repeat=3)), dtype=float)   # 8 vertex offsets
_G = np.array([-1, 1]) / np.sqrt(3) * 0.5 + 0.5                          # 2-point Gauss on [0,1]


def _shape_grads(xi):
    """dN_a/dxi (8,3) for the trilinear hexahedron on the unit cube at local point xi."""
    g = np.zeros((8, 3))
    for a, o in enumerate(OFF):
        f = [x if oo else 1 - x for x, oo in zip(xi, o)]
        s = [1 if oo else -1 for oo in o]
        g[a] = [s[0] * f[1] * f[2], f[0] * s[1] * f[2], f[0] * f[1] * s[2]]
    return g


def _element_matrices(nu):
    """Unit-cube element matrices: conduction (8,8) for k=1, elasticity (24,24) for E=1.
    For a cube of side h both scale by h (3D: grad ~ 1/h, volume ~ h^3)."""
    lam = nu / ((1 + nu) * (1 - 2 * nu))
    mu = 1 / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] += 2 * mu
    D[3:, 3:] = np.eye(3) * mu
    Kt = np.zeros((8, 8))
    Ke = np.zeros((24, 24))
    for xi in itertools.product(_G, repeat=3):
        g = _shape_grads(xi)
        Kt += g @ g.T / 8
        B = np.zeros((6, 24))
        for a in range(8):
            gx, gy, gz = g[a]
            B[0, 3 * a] = gx
            B[1, 3 * a + 1] = gy
            B[2, 3 * a + 2] = gz
            B[3, 3 * a + 1], B[3, 3 * a + 2] = gz, gy      # gamma_yz
            B[4, 3 * a], B[4, 3 * a + 2] = gz, gx          # gamma_zx
            B[5, 3 * a], B[5, 3 * a + 1] = gy, gx          # gamma_xy
        Ke += B.T @ D @ B / 8
    return Kt, Ke


def voxelize(truss, r, n):
    """Boolean (n,n,n) solid mask of the capsule lattice in the periodic cell [-1,1]^3."""
    L = float(truss.period[0])
    h = L / n
    lo0 = -L / 2
    solid = np.zeros((n, n, n), bool)
    for (i, _), d in zip(truss.edges, truss.d):
        p = truss.pos[i]
        q = p + d
        lo = np.minimum(p, q) - r
        hi = np.maximum(p, q) + r
        ia = np.ceil((lo - lo0) / h - 0.5).astype(int)
        ib = np.floor((hi - lo0) / h - 0.5).astype(int)
        ax = [np.arange(a, b + 1) for a, b in zip(ia, ib)]
        X, Y, Z = np.meshgrid(*[lo0 + (k + 0.5) * h for k in ax], indexing="ij")
        P = np.stack([X, Y, Z], -1) - p
        t = np.clip(P @ d / (d @ d), 0, 1)
        dist2 = ((P - t[..., None] * d) ** 2).sum(-1)
        I, J, K = np.meshgrid(*[k % n for k in ax], indexing="ij")
        m = dist2 <= r * r
        solid[I[m], J[m], K[m]] = True
    return solid


def _mesh(solid):
    """Element -> node connectivity (periodic) for the solid voxels, largest cluster only."""
    n = solid.shape[0]
    v = np.argwhere(solid)
    conn = np.zeros((len(v), 8), np.int64)
    for a, o in enumerate(OFF.astype(int)):
        w = (v + o) % n
        conn[:, a] = (w[:, 0] * n + w[:, 1]) * n + w[:, 2]
    used, conn = np.unique(conn, return_inverse=True)
    conn = conn.reshape(-1, 8)
    ne, nn = len(conn), len(used)
    # element-node incidence -> connected components of elements sharing a node
    inc = coo_matrix((np.ones(ne * 8), (np.repeat(np.arange(ne), 8), conn.ravel())), shape=(ne, nn)).tocsr()
    nc, lab = connected_components(inc @ inc.T, directed=False)
    keep = lab == np.bincount(lab).argmax()
    dropped = 1 - keep.mean()
    conn = conn[keep]
    used2, conn = np.unique(conn, return_inverse=True)
    return conn.reshape(-1, 8), len(used2), dropped


def _assemble(conn, Kel, ndof_node, nnode):
    dofs = (conn[:, :, None] * ndof_node + np.arange(ndof_node)).reshape(len(conn), -1).astype(np.int32)
    k = dofs.shape[1]
    rows = np.repeat(dofs, k, axis=1).ravel()
    cols = np.tile(dofs, (1, k)).ravel()
    vals = np.tile(Kel.ravel(), len(conn))
    K = coo_matrix((vals, (rows, cols)), shape=(nnode * ndof_node,) * 2).tocsr()
    K.sum_duplicates()
    return K, dofs


def _solve_homog(conn, nnode, Kel, ndof_node, affine_el, V, tol):
    """affine_el: (n_load, k) affine element vector (same for every element on a uniform grid).
    Returns the (n_load, n_load) homogenized matrix and max relative residual."""
    import pyamg
    from scipy.sparse.linalg import cg

    K, dofs = _assemble(conn, Kel, ndof_node, nnode)
    N = K.shape[0]
    # translations are the exact null space of the periodic problem; tiny shift makes K SPD
    K = K + 1e-12 * K.diagonal().mean() * _eye(N)
    B = np.kron(np.ones((nnode, 1)), np.eye(ndof_node))
    ml = pyamg.smoothed_aggregation_solver(K, B=B, symmetry="hermitian", max_coarse=500)
    nl = len(affine_el)
    T = np.zeros((nl, len(conn), dofs.shape[1]))
    res = 0.0
    for L in range(nl):
        fe = -(Kel @ affine_el[L])
        f = np.bincount(dofs.ravel(), np.tile(fe, len(conn)), minlength=N)
        f -= B @ np.linalg.lstsq(B, f, rcond=None)[0]          # keep rhs consistent with null space
        # scipy CG with the AMG hierarchy as preconditioner (pyamg's own Krylov wrappers break across scipy versions)
        x, info = cg(K, f, rtol=tol, atol=0.0, maxiter=2000, M=ml.aspreconditioner(cycle="V"))
        if info != 0:
            raise RuntimeError(f"CG did not converge (info={info})")
        res = max(res, np.linalg.norm(f - K @ x) / max(np.linalg.norm(f), 1e-30))
        T[L] = x[dofs] + affine_el[L]
    H = np.einsum("aek,kl,bel->ab", T, Kel, T) / V
    return H, res


def _eye(N):
    from scipy.sparse import identity
    return identity(N, format="csr")


def homogenize(truss, r, n, nu=0.3, tol=1e-9, which=("kappa", "C")):
    """Voxel-FE kappa/k_s (3,3) and C/E_s (6,6, Voigt, engineering shear) of the capsule lattice."""
    solid = voxelize(truss, r, n)
    conn, nnode, dropped = _mesh(solid)
    h = float(truss.period[0]) / n
    V = truss.volume
    Kt, Ke = _element_matrices(nu)
    x = OFF * h                                              # vertex coordinates relative to element corner
    out = {"rho_vox": len(conn) / n**3, "dropped": dropped, "n": n, "n_elem": len(conn)}
    if "kappa" in which:
        aff = np.array([x @ g for g in np.eye(3)])            # (3, 8)
        out["kappa"], out["res_kappa"] = _solve_homog(conn, nnode, Kt * h, 1, aff, V, tol)
    if "C" in which:
        aff = np.array([(x @ e.T).ravel() for e in unit_strains()])   # (6, 24): u = eps x
        out["C"], out["res_C"] = _solve_homog(conn, nnode, Ke * h, 3, aff, V, tol)
    return out
