"""Independent-code check of the voxel FE homogenization with scikit-fem.

Our cells are mirror-symmetric about x=0, y=0, z=0 (and, by periodicity, x=1 ...), so the octant [0,1]^3 bounded by
mirror planes gives the exact homogenized diagonal properties with simple boundary conditions:
    kappa_aa : T = 0 on a = 0, T = 1 on a = 1, insulated elsewhere          -> kappa_aa = T^T K T / V_octant
    C_aaaa   : u_a = 0 / 1 on a = 0 / 1, u_b = 0 on b = 0, 1 (rollers)       -> C_aaaa  = u^T K u / V_octant
These are solved with scikit-fem (its own trilinear hex assembly, direct solver) on the octant of the same voxel
geometry, and compared with our periodic voxel solver (trussthermo.voxel) on the full cell.

Example: python scripts/indep_check.py --data data/gen1M --n-struct 10 --res 96
"""
import os
# one BLAS thread per worker process: many processes x many OpenBLAS threads exceeds the per-user thread limit
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy import sparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from trussthermo import voxel  # noqa: E402
from trussthermo.geometry import zheng_to_periodic  # noqa: E402
from trussthermo.stiffness import radius_for_density  # noqa: E402

NN = 27
NU = 0.3
_ADJ = _POS = None


def _init(adj, pos):
    global _ADJ, _POS
    _ADJ, _POS = adj, pos


def skfem_octant(solid_oct, nu=NU):
    """Diagonal kappa (3,) and C_aaaa (3,) of the octant voxel solid with mirror-plane boundary conditions."""
    from skfem import Basis, ElementHex1, ElementVectorH1, MeshHex, asm, condense, solve
    from skfem.models.elasticity import lame_parameters, linear_elasticity
    from skfem.models.poisson import laplace

    m = solid_oct.shape[0]
    g = np.linspace(0.0, 1.0, m + 1)
    mesh = MeshHex.init_tensor(g, g, g)
    cen = mesh.p[:, mesh.t].mean(axis=1)                         # element centroids
    ijk = np.clip((cen * m).astype(int), 0, m - 1)
    keep = np.where(solid_oct[ijk[0], ijk[1], ijk[2]])[0]
    mesh = mesh.restrict(keep)
    bt = Basis(mesh, ElementHex1())
    Kt = asm(laplace, bt)
    be = Basis(mesh, ElementVectorH1(ElementHex1()))
    Ke = asm(linear_elasticity(*lame_parameters(1.0, nu)), be)
    tol = 1e-9
    kap, Caa = np.zeros(3), np.zeros(3)
    for a in range(3):
        lo = bt.get_dofs(lambda x, a=a: np.abs(x[a]) < tol).all()
        hi = bt.get_dofs(lambda x, a=a: np.abs(x[a] - 1) < tol).all()
        T = np.zeros(bt.N)
        T[hi] = 1.0
        D = np.concatenate([lo, hi])
        T = solve(*condense(Kt, np.zeros(bt.N), x=T, D=D))
        kap[a] = T @ Kt @ T
        u = np.zeros(be.N)
        Ds = []
        for b in range(3):
            for face in (0.0, 1.0):
                dofs = be.get_dofs(lambda x, b=b, face=face: np.abs(x[b] - face) < tol)
                comp = dofs.nodal[["u^1", "u^2", "u^3"][b]]
                Ds.append(comp)
                if b == a and face == 1.0:
                    u[comp] = 1.0
        D = np.unique(np.concatenate(Ds))
        u = solve(*condense(Ke, np.zeros(be.N), x=u, D=D))
        Caa[a] = u @ Ke @ u
    return kap, Caa


def _job(arg):
    i, rho, n = arg
    t0 = time.time()
    t = zheng_to_periodic(_ADJ[i * NN:(i + 1) * NN].toarray(), _POS[i * NN:(i + 1) * NN])
    r = radius_for_density(t, rho)
    ours = voxel.homogenize(t, r, n, nu=NU)
    solid = voxel.voxelize(t, r, n)
    h = n // 2
    k_sk, C_sk = skfem_octant(solid[h:, h:, h:])
    return dict(idx=i, rho=rho, n=n, k_ours=np.diag(ours["kappa"]), C_ours=np.diag(ours["C"])[:3],
                k_skfem=k_sk, C_skfem=C_sk, rho_ours=ours["rho_vox"], rho_oct=solid[h:, h:, h:].mean(),
                sec=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n-struct", type=int, default=10)
    ap.add_argument("--rho", type=float, default=0.15)
    ap.add_argument("--res", type=int, default=96, help="voxels per full cell edge (even)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    adj = sparse.load_npz(os.path.join(a.data, "adjacency-matrix.npz")).tocsr()
    pos = sparse.load_npz(os.path.join(a.data, "node-position.npz")).toarray()
    N = adj.shape[0] // NN
    pick = np.random.default_rng(a.seed).choice(N, a.n_struct, replace=False)
    W = a.workers or min(a.n_struct, int(os.environ.get("SLURM_CPUS_ON_NODE", len(os.sched_getaffinity(0)))))
    with Pool(W, initializer=_init, initargs=(adj, pos), maxtasksperchild=1) as pool:
        rows = pool.map(_job, [(int(i), a.rho, a.res) for i in pick], chunksize=1)
    np.set_printoptions(precision=5, suppress=True, linewidth=160)
    print(f"{'idx':>8s} {'solid (full/octant)':>20s}  kappa_aa: ours / scikit-fem            C_aaaa: ours / scikit-fem")
    dk, dc = [], []
    for r in rows:
        dk.append(np.abs(r["k_ours"] / r["k_skfem"] - 1).max())
        dc.append(np.abs(r["C_ours"] / r["C_skfem"] - 1).max())
        print(f"{r['idx']:8d} {r['rho_ours']:.4f}/{r['rho_oct']:.4f}  {r['k_ours']} / {r['k_skfem']}   {r['C_ours']} / {r['C_skfem']}")
    print(f"max relative difference: kappa {max(dk):.2e}   C_aaaa {max(dc):.2e}   "
          f"(median time per structure {np.median([r['sec'] for r in rows]):.0f}s)")


if __name__ == "__main__":
    main()
