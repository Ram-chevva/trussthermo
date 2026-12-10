"""Full-3D check of the strut-level labels on a sample of structures (CPU, whole node).

For each sampled structure and density, the same strut radius r is used for
    network conductivity (resistor network), beam-FE stiffness (Timoshenko frame), and
    voxel FE of the capsule solid (trussthermo.voxel), at a resolution giving ~8-10 voxels per strut diameter.
Sample: --n-random structures drawn uniformly + --n-decoupled from the top 10% by E_i/kappa_ii at rho=0.15.

Output: voxel_check.npz (one row per structure x density) and a printed summary:
    voxel / strut-model ratios, solid fraction, bound checks
        sharp network bound   C_iijj/E <= tr(kappa)/k
        Gibiansky-Torquato porous-continuum bound (isotropic/cubic) C_iijj/E <= tr(kappa)/(k (1 - nu))
    and whether the decoupling ranking (mean E_i/kappa_ii) survives (Spearman between models).
"""
import os
# one BLAS thread per worker process: 64 processes x 64 OpenBLAS threads exceeds the per-user thread limit
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy import sparse
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from trussthermo import voxel  # noqa: E402
from trussthermo.geometry import zheng_to_periodic  # noqa: E402
from trussthermo.stiffness import radius_for_density, stiffness  # noqa: E402
from trussthermo.thermal import conductivity  # noqa: E402

NN = 27
NU = 0.3
RES = {0.05: 192, 0.15: 128, 0.30: 96}     # ~8-10 voxels across the median strut diameter
_ADJ = _POS = None


def _init(adj, pos):
    global _ADJ, _POS
    _ADJ, _POS = adj, pos


def _young(C):
    return 1.0 / np.diag(np.linalg.inv(C))[:3]


def _job(arg):
    i, rho, n = arg
    t0 = time.time()
    t = zheng_to_periodic(_ADJ[i * NN:(i + 1) * NN].toarray(), _POS[i * NN:(i + 1) * NN])
    r = radius_for_density(t, rho)
    A = np.pi * r * r
    k_net = conductivity(t, np.full(len(t.edges), A))
    C_beam = stiffness(t, r, nu=NU)
    o = voxel.homogenize(t, r, n, nu=NU)
    return dict(idx=i, rho=rho, n=n, r=r, rho_vox=o["rho_vox"], dropped=o["dropped"], n_elem=o["n_elem"],
                k_net=k_net, C_beam=C_beam, k_vox=o["kappa"], C_vox=o["C"],
                res_k=o["res_kappa"], res_C=o["res_C"], sec=time.time() - t0)


def n_workers(mem_per_job_gb=8.0):
    cores = int(os.environ.get("SLURM_CPUS_ON_NODE", len(os.sched_getaffinity(0))))
    mem_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    return max(1, min(cores, int(mem_gb * 0.85 / mem_per_job_gb)))


def summarize(rows):
    np.set_printoptions(precision=3, suppress=True, linewidth=160)
    q = lambda x: np.percentile(x, [5, 50, 95])  # noqa: E731
    print("\nratios voxel / strut model (same strut radius), percentiles 5/50/95")
    for rho in sorted({r["rho"] for r in rows}):
        R = [r for r in rows if r["rho"] == rho]
        kv = np.array([np.diag(r["k_vox"]) for r in R]).ravel()
        kn = np.array([np.diag(r["k_net"]) for r in R]).ravel()
        Ev = np.array([_young(r["C_vox"]) for r in R]).ravel()
        Eb = np.array([_young(r["C_beam"]) for r in R]).ravel()
        G = lambda C: np.array([np.diag(c)[3:] for c in C]).ravel()  # noqa: E731
        Gv, Gb = G([r["C_vox"] for r in R]), G([r["C_beam"] for r in R])
        trk = np.array([np.trace(r["k_vox"]) for r in R])
        cv = np.array([r["C_vox"][:3, :3].sum() for r in R])
        sharp = trk - cv                       # >= 0 if the network bound holds in the solid
        gt = trk / (1 - NU) - cv               # >= 0 required by Gibiansky-Torquato (isotropic/cubic only)
        dv = np.array([(_young(r["C_vox"]) / np.diag(r["k_vox"])).mean() for r in R])
        db = np.array([(_young(r["C_beam"]) / np.diag(r["k_net"])).mean() for r in R])
        print(f"rho={rho}: structures {len(R)}  voxels/diameter ~{2 * np.median([r['r'] for r in R]) / (2 / R[0]['n']):.1f}"
              f"  solid fraction voxel/nominal {q(np.array([r['rho_vox'] for r in R]) / rho)}")
        print(f"   kappa_ii {q(kv / kn)}   E_i {q(Ev / Eb)}   shear C44-66 {q(Gv / Gb)}")
        print(f"   bound tr(kappa)/k >= C_iijj/E (sharp network): violations {(sharp < 0).sum()}/{len(R)}"
              f"   min tr(kappa)/C_iijj {np.min(trk / cv):.4f}")
        print(f"   GT continuum form (factor 1/(1-nu)): violations {(gt < 0).sum()}/{len(R)}")
        print(f"   decoupling E/kappa: Spearman voxel vs strut models {spearmanr(dv, db).statistic:.3f}"
              f"   max solver residual {max(max(r['res_k'], r['res_C']) for r in R):.1e}"
              f"   median time {np.median([r['sec'] for r in R]):.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-random", type=int, default=40)
    ap.add_argument("--n-decoupled", type=int, default=20)
    ap.add_argument("--rhos", type=float, nargs="+", default=[0.05, 0.15, 0.30])
    ap.add_argument("--res-scale", type=float, default=1.0, help="multiply voxel resolutions (e.g. 0.25 for a smoke test)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--labels", default=None, help="dir with kappa.npz / stiffness_rho0.15.npz (default --data)")
    ap.add_argument("--rerun", default=None, help="voxel_check.npz of an earlier run: rerun its rows at --res-scale")
    ap.add_argument("--only-violators", action="store_true", help="with --rerun: only rows violating the sharp bound")
    ap.add_argument("--mem-per-job", type=float, default=8.0, help="GB per voxel solve (sets the worker count)")
    a = ap.parse_args()
    out = a.out or os.path.join(a.data, "voxel_check.npz")
    adj = sparse.load_npz(os.path.join(a.data, "adjacency-matrix.npz")).tocsr()
    pos = sparse.load_npz(os.path.join(a.data, "node-position.npz")).toarray()
    if a.rerun:
        P = np.load(a.rerun)
        sel = np.ones(len(P["idx"]), bool)
        if a.only_violators:
            trk = np.einsum("nii->n", P["k_vox"])
            sel = trk < P["C_vox"][:, :3, :3].sum((1, 2))
        jobs = [(int(i), float(r), max(16, int(round(RES[round(float(r), 2)] * a.res_scale))))
                for i, r in zip(P["idx"][sel], P["rho"][sel])]
        pick = np.unique(P["idx"][sel])
    else:
        L = a.labels or a.data
        K = np.load(os.path.join(L, "kappa.npz"))
        S = np.load(os.path.join(L, "stiffness_rho0.15.npz"))
        E = 1.0 / np.einsum("nii->ni", np.linalg.inv(S["C"]))[:, :3]
        score = (E / np.einsum("nii->ni", K["kappa"])).mean(1)
        rng = np.random.default_rng(a.seed)
        top = np.where(score >= np.quantile(score, 0.9))[0]
        pick = np.concatenate([rng.choice(len(score), a.n_random, replace=False),
                               rng.choice(top, a.n_decoupled, replace=False) if a.n_decoupled else np.zeros(0, int)])
        pick = np.unique(pick)
        jobs = [(int(i), rho, max(16, int(round(RES[rho] * a.res_scale)))) for rho in a.rhos for i in pick]
    jobs.sort(key=lambda j: -j[2])                     # largest grids first for better load balance
    W = a.workers or n_workers(a.mem_per_job * a.res_scale ** 3)
    print(f"structures {len(pick)} x densities {a.rhos} = {len(jobs)} solves, workers {W}", flush=True)
    t0, rows = time.time(), []
    with Pool(W, initializer=_init, initargs=(adj, pos), maxtasksperchild=1) as pool:
        for c, row in enumerate(pool.imap_unordered(_job, jobs)):
            rows.append(row)
            if (c + 1) % 10 == 0 or c + 1 == len(jobs):
                print(f"  {c + 1}/{len(jobs)} done  {time.time() - t0:.0f}s", flush=True)
                np.savez(out, **{k: np.array([r[k] for r in rows]) for k in rows[0]})
    print(f"saved {len(rows)} rows -> {out}")
    summarize(rows)


if __name__ == "__main__":
    main()
