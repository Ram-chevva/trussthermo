"""Full-3D (voxel FE) check of steered designs and the standard lattices at RHO = 0.15.

For every design: strut-model objectives vs voxel-FE objectives, and the tensor-bound ratio in both models
(<= 1 is guaranteed only for the strut network). Answers: do the steered designs keep their advantage over
standard lattices in a real solid, and do the bound-attaining shear designs stay near the bound?

Example: python scripts/voxel_designs.py --designs runs/steer/designs.npz --out runs/steer/voxel_designs.npz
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

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from trussthermo import voxel  # noqa: E402
from trussthermo.bounds import tensor_bound_ratio  # noqa: E402
from trussthermo.geometry import zheng_to_periodic  # noqa: E402
from trussthermo.lattices import standard_lattices  # noqa: E402
from trussthermo.stiffness import radius_for_density, stiffness  # noqa: E402
from trussthermo.thermal import conductivity  # noqa: E402

RHO, NU = 0.15, 0.3


def objectives(C, k):
    """Shear efficiency, cross decoupling (E_3/k_33) / (E_1/k_11) and bound ratio; NaN if C or kappa is singular."""
    kd = np.diag(k)
    if np.linalg.eigvalsh(C).min() <= 1e-9 * np.abs(C).max() or kd.min() <= 1e-9 * kd.max():
        return dict(shear=np.nan, cross=np.nan, bound=np.nan)
    E = 1.0 / np.diag(np.linalg.inv(C))[:3]
    return dict(shear=float(C[3, 3] / ((kd[1] + kd[2]) / 4)),
                cross=float((E[2] / kd[2]) / (E[0] / kd[0])),
                bound=tensor_bound_ratio(C, k))


def _job(arg):
    name, t, n = arg
    t0 = time.time()
    r = radius_for_density(t, RHO)
    k_net = conductivity(t, np.full(len(t.edges), np.pi * r * r))
    C_beam = stiffness(t, r, nu=NU)
    o = voxel.homogenize(t, r, n, nu=NU)
    return dict(name=name, strut=objectives(C_beam, k_net), vox=objectives(o["C"], o["kappa"]),
                rho_vox=o["rho_vox"], k_net=k_net, C_beam=C_beam, k_vox=o["kappa"], C_vox=o["C"], sec=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", required=True, nargs="+", help="one or more designs.npz from export_designs.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    jobs = [(f"std:{n}", t, a.res) for n, t in standard_lattices().items()]
    for path in a.designs:
        D = np.load(path)
        for j in range(len(D["adj"])):
            jobs.append((f"{D['objective'][j]}#{j}:{D['method'][j]}", zheng_to_periodic(D["adj"][j], D["pos"][j]), a.res))
    cores = int(os.environ.get("SLURM_CPUS_ON_NODE", len(os.sched_getaffinity(0))))
    mem_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    W = a.workers or max(1, min(cores, int(mem_gb * 0.85 / 8), len(jobs)))
    print(f"{len(jobs)} voxel solves at n={a.res}, workers {W}", flush=True)
    with Pool(W, maxtasksperchild=1) as pool:
        rows = pool.map(_job, jobs, chunksize=1)
    print(f"\n{'design':34s} {'shear eff. strut -> voxel':>26s} {'cross decoupling strut -> voxel':>32s} {'bound strut / voxel':>20s}")
    for r in rows:
        print(f"{r['name']:34s} {r['strut']['shear']:10.3f} -> {r['vox']['shear']:7.3f}     {r['strut']['cross']:12.2f} -> "
              f"{r['vox']['cross']:8.2f}     {r['strut']['bound']:7.4f} / {r['vox']['bound']:7.4f}")
    np.savez(a.out, name=np.array([r["name"] for r in rows]),
             **{f"{m}_{q}": np.array([r[m][q] for r in rows]) for m in ("strut", "vox") for q in ("shear", "cross", "bound")},
             rho_vox=np.array([r["rho_vox"] for r in rows]), k_net=np.array([r["k_net"] for r in rows]),
             C_beam=np.array([r["C_beam"] for r in rows]), k_vox=np.array([r["k_vox"] for r in rows]),
             C_vox=np.array([r["C_vox"] for r in rows]))
    print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()
