"""Collect the data behind the report figures into one archive (small enough to download).

Contents of the archive:
    q1_sample.npz       random sample per dataset and density: directional E_i/E_s, kappa_ii/k_s, shear G/E_s, the
                        tensor-bound ratio max_eps eps:C:eps / tr(eps kappa eps^T) and the trace ratio C_iijj / tr kappa
    q3_targets.npz      target objectives: best design per (method, seed) and a sample of all designs, (E_3, kappa_33)
    summary/<run>_<objective>.json   per-seed results and best-so-far curves (steer_v3, steer_v3_ppo)
    voxel/*.npz         voxel checks (random and decoupled structures; steered and ETH-best designs)
    designs/*.npz       top steered designs and ETH-best structures (adjacency, positions)
    fidelity.npz        strut -> voxel correction model results (if present)

Example (interactive node):
    python scripts/figure_data.py --out runs/figdata.tar.gz
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import glob
import io
import sys
import tarfile
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from trussthermo.bounds import tensor_bound_ratio  # noqa: E402

TARGETS = ("target_inside", "target_edge", "target_beyond_data", "target_beyond_bound")


def _ratio(args):
    C, k = args
    return tensor_bound_ratio(C, k)


def q1_sample(datasets, n, rng, pool):
    out = {}
    for tag, d, rhos in datasets:
        K = np.load(os.path.join(d, "kappa.npz"))
        kap = K["kappa"] / float(K["rho"])                      # conductivity per unit density (network: exact)
        for r in rhos:
            path = os.path.join(d, f"stiffness_rho{r}.npz")
            if not os.path.exists(path):
                print(f"  missing {path}, skipped")
                continue
            S = np.load(path)
            C = S["C"]
            if len(C) != len(kap) or ("idx" in S.files and "idx" in K.files and not np.array_equal(S["idx"], K["idx"])):
                raise ValueError(f"{tag}: kappa and stiffness rows are not aligned")
            sel = np.sort(rng.choice(len(C), min(n, len(C)), replace=False))
            Cs, ks = C[sel], kap[sel] * float(r)
            E = 1.0 / np.einsum("nii->ni", np.linalg.inv(Cs))[:, :3]
            ratio = np.array(pool.map(_ratio, list(zip(Cs, ks)), chunksize=500))
            key = f"{tag}_{r}"
            out.update({f"{key}_E": E, f"{key}_k": np.einsum("nii->ni", ks), f"{key}_G": np.einsum("nii->ni", Cs)[:, 3:],
                        f"{key}_bound": ratio, f"{key}_trace": Cs[:, :3, :3].sum((1, 2)) / np.einsum("nii->n", ks)})
            print(f"  {key}: {len(sel)} of {len(C)} structures, max bound ratio in sample {ratio.max():.6f}", flush=True)
    return {k: v.astype(np.float32) for k, v in out.items()}


def q3_targets(runs, n, rng):
    out = {}
    for run in ("steer_v3", "steer_v3_ppo"):
        for obj in TARGETS:
            path = os.path.join(runs, run, obj, "steer_results.npz")
            if not os.path.exists(path):
                continue
            R = np.load(path)
            meth, seed, rew, E, K = R["method"], R["seed"], R["reward"], R["E"], R["kappa"]
            mine = R["objective"] == obj
            for m in np.unique(meth[mine]):
                rows = np.where(mine & (meth == m) & np.isfinite(rew))[0]
                best = [rows[seed[rows] == s][np.argmax(rew[rows[seed[rows] == s]])] for s in np.unique(seed[rows])]
                samp = np.sort(rng.choice(rows, min(n, len(rows)), replace=False))
                key = f"{obj}|{m}"
                out[key + "|best"] = np.column_stack([E[best, 2], K[best, 2], rew[best]]).astype(np.float32)
                out[key + "|sample"] = np.column_stack([E[samp, 2], K[samp, 2]]).astype(np.float32)
            print(f"  {run}/{obj}: methods {[str(m) for m in np.unique(meth[mine])]}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", default="data/gen1M")
    ap.add_argument("--eth", default="data/eth")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=60000, help="structures sampled per dataset and density")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    W = a.workers or int(os.environ.get("SLURM_CPUS_ON_NODE", len(os.sched_getaffinity(0))))

    def add_bytes(tar, name, data):
        info = tarfile.TarInfo(name)
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))

    def add_npz(tar, name, arrays):
        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        add_bytes(tar, name, buf.getvalue())

    with tarfile.open(a.out, "w:gz") as tar:
        print("Q1 sample", flush=True)
        with Pool(W) as pool:
            add_npz(tar, "q1_sample.npz", q1_sample([("ours", a.ours, ("0.05", "0.15", "0.30")),
                                                     ("eth", a.eth, ("0.15",))], a.n, rng, pool))
        print("Q3 targets", flush=True)
        add_npz(tar, "q3_targets.npz", q3_targets(a.runs, 3000, rng))
        files = {}
        for run in ("steer_v3", "steer_v3_ppo"):
            for p in glob.glob(os.path.join(a.runs, run, "*", "summary.json")):
                files[f"summary/{run}_{os.path.basename(os.path.dirname(p))}.json"] = p
        for name in ("voxel_check.npz", "voxel_violators_hires.npz", "voxel_gen1000.npz", "voxel_eth1000.npz", "fidelity.npz"):
            p = os.path.join(a.runs, name)
            if os.path.exists(p):
                files[("" if name == "fidelity.npz" else "voxel/") + name] = p
        for name in ("voxel_designs.npz", "voxel_eth_best.npz"):
            p = os.path.join(a.runs, "steer_v3", name)
            if os.path.exists(p):
                files["voxel/" + name] = p
        for p in glob.glob(os.path.join(a.runs, "steer_v3", "designs_*.npz")):
            files["designs/" + os.path.basename(p)] = p
        for name, p in sorted(files.items()):
            tar.add(p, arcname=name)
            print(f"  added {name} ({os.path.getsize(p) / 1e6:.1f} MB)")
    print(f"saved -> {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
