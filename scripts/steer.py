"""Q3: compare steering methods on the pretrained truss VAE under a matched exact-evaluation budget.

Example:
    python scripts/steer.py --latent data/eth/eth_latent.npz --weights vae_weights \
        --surrogate runs/latent_surr/latent_surrogate.pt --out runs/steer --budget 2000 --seeds 0 1 2 3 4
Output: <out>/steer_results.npz (every exactly evaluated design: objective, method, seed, reward, E, kappa,
shear G, tensor-bound ratio, number of interpenetrating pieces, z), <out>/summary.json (per-seed results, learning
curves, counts of invalid proposals by reason) and a printed summary against the best structures in the ETH dataset.
Across seeds, the summary prints the mean of the best reward and medians of the surrogate overestimate.
"""
import os
# one BLAS thread per worker process: many processes x many OpenBLAS threads exceeds the per-user thread limit
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from trussthermo import steer  # noqa: E402
from trussthermo import zheng_vae as zv  # noqa: E402

METHODS = ("random", "cmaes", "policy_exact", "policy_surrogate", "ppo_exact", "ppo_surrogate", "gradient")


def n_workers():
    if "SLURM_CPUS_ON_NODE" in os.environ:
        return int(os.environ["SLURM_CPUS_ON_NODE"])
    return len(os.sched_getaffinity(0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--surrogate", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--objectives", nargs="+", default=None,
                    help="default: shear_efficiency cross_decoupled, plus the four targets with --targets")
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--budget", type=int, default=2000, help="exact evaluations per (objective, method, seed)")
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--targets", action="store_true",
                    help="add target-matching objectives (inside / edge / beyond the data / beyond the bound)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(1)
    d = np.load(a.latent)
    Z, Y = d["mu"], d["y"]
    span = np.exp(Y[:, 3:6]).min(1) > 1e-6                            # data that conduct (hence span) in all 3 axes
    print(f"ETH structures conducting in all three axes: {int(span.sum())} of {len(Y)}")
    Z, Y, rok = Z[span], Y[span], d["recon_ok"][span]
    Z_ok = Z[rok] if rok.sum() >= 1000 else Z                          # start points: faithfully encoded structures
    print(f"start latents: {len(Z_ok)} (exactly reconstructed {int(rok.sum())} of {len(Z)})")
    sd = Z_ok.std(0)
    vae, _ = zv.load(os.path.join(a.weights, "best_model.pt"))
    sur = steer.LatentSurrogate()
    sur.load_state_dict(torch.load(a.surrogate, map_location="cpu", weights_only=True))
    sur.eval()
    for p in sur.parameters():
        p.requires_grad_(False)
    W = a.workers or n_workers()
    rho = steer.RHO
    objectives = list(a.objectives or steer.DEFAULT_OBJECTIVES)
    if a.targets:
        kz, rz = np.exp(Y[:, 5]), np.exp(Y[:, 2] - Y[:, 5])          # kappa_33/rho and E_3/kappa_33 in the data
        tdef = {"target_inside": (np.median(kz), np.median(rz)),
                "target_edge": (np.quantile(kz, 0.99), np.quantile(rz, 0.99)),
                "target_beyond_data": (min(0.9, 1.5 * np.quantile(kz, 0.99)), 0.95),
                "target_beyond_bound": (np.median(kz), 1.3)}
        for name, (k_rel, r) in tdef.items():
            steer.TARGETS[name] = (float(np.log(rho * k_rel * r)), float(np.log(rho * k_rel)))
            if a.objectives is None:
                objectives.append(name)
            print(f"{name}: kappa_33/rho = {k_rel:.3f}, E_3/kappa_33 = {r:.3f}")
    unknown = [o for o in objectives if o not in steer.OBJECTIVES and o not in steer.TARGETS]
    if unknown:
        ap.error(f"unknown objectives {unknown} (target_* objectives need --targets)")
    std = {n: steer.truss_props(t) for n, t in steer.standard_lattices().items()}
    rows, summary = [], {}
    t0 = time.time()
    with Pool(W) as pool:
        for obj in objectives:
            data_r = steer.objective(obj, rho * np.exp(Y[:, :3]), rho * np.exp(Y[:, 3:6]), rho * np.exp(Y[:, 6:]))
            ceiling = {"dataset_max": float(data_r.max()), "dataset_top1pct": float(np.quantile(data_r, 0.99)),
                       "dataset_median": float(np.median(data_r))}
            ceiling.update({f"std_{n}": float(steer.objective(obj, p["E"], p["kappa"], p["G"])) for n, p in std.items()})
            summary[obj] = {"dataset": ceiling}
            print(f"\n=== objective {obj}: ETH dataset max {ceiling['dataset_max']:.3f}  top 1% "
                  f"{ceiling['dataset_top1pct']:.3f}  median {ceiling['dataset_median']:.3f}  | standard lattices "
                  + "  ".join(f"{n} {ceiling['std_' + n]:.3f}" for n in std), flush=True)
            for meth in a.methods:
                res = []
                for seed in a.seeds:
                    rng = np.random.default_rng(seed)
                    torch.manual_seed(seed)
                    ev = steer.Evaluator(vae, pool)
                    if meth == "random":
                        tr = steer.run_random(ev, obj, Z_ok, sd, a.budget, a.batch, rng)
                    elif meth == "cmaes":
                        tr = steer.run_cmaes(ev, obj, Z_ok, sd, a.budget, a.batch, rng)
                    elif meth == "policy_exact":
                        tr = steer.run_policy(ev, obj, Z_ok, sd, a.budget, a.batch, rng, reward="exact")
                    elif meth == "policy_surrogate":
                        tr = steer.run_policy(ev, obj, Z_ok, sd, a.budget, a.batch, rng, reward="surrogate", surrogate=sur)
                    elif meth == "ppo_exact":
                        tr = steer.run_ppo(ev, obj, Z_ok, sd, a.budget, a.batch, rng, reward="exact")
                    elif meth == "ppo_surrogate":
                        tr = steer.run_ppo(ev, obj, Z_ok, sd, a.budget, a.batch, rng, reward="surrogate", surrogate=sur)
                    elif meth == "gradient":
                        tr = steer.run_gradient(ev, obj, Z_ok, sd, a.budget, a.batch, rng, sur)
                    else:
                        ap.error(f"unknown method {meth}")
                    top = tr.top(20)
                    rew = np.array(tr.rew)
                    with torch.no_grad():
                        sur_top = sur.objective(torch.as_tensor(np.array([tr.z[i] for i in top]), dtype=torch.float32), obj).numpy()
                    bound_max = max((tr.props[i]["bound"] for i in top), default=np.nan)
                    pieces_top = int(sum(tr.props[i]["pieces"] > 1 for i in top))
                    ib = int(np.argmax(rew))
                    pb = tr.props[ib]
                    extra = {}
                    if obj in steer.TARGETS:
                        lE, lk = steer.TARGETS[obj]
                        extra = dict(hit=bool(abs(np.log(pb["E"][2]) - lE) < 0.05 and abs(np.log(pb["kappa"][2]) - lk) < 0.05),
                                     best_k_rel=float(pb["kappa"][2] / steer.RHO), best_ratio=float(pb["E"][2] / pb["kappa"][2]),
                                     max_E_over_kappa=float(max(p["E"][2] / p["kappa"][2] for p in tr.props if p)))
                    if obj == "cross_kfloor":
                        dec = lambda p: float((p["E"][2] / p["kappa"][2]) / (p["E"][0] / p["kappa"][0]))
                        extra = dict(best_kx=float(pb["kappa"][0]), best_decoupling=dec(pb),
                                     feasible_top20=float(np.mean([tr.props[i]["kappa"][0] >= steer.KFLOOR for i in top])))
                    res.append(dict(**extra, best=float(rew.max()), top20_median=float(np.median(rew[top])),
                                    valid=float(np.isfinite(rew).mean()), unique_top20=len(top),
                                    surrogate_minus_exact_top20=float(np.median(sur_top - rew[top])),
                                    beats_dataset_max=int((rew[top] > ceiling["dataset_max"]).sum()),
                                    bound_max_top20=float(bound_max), interpenetrating_top20=pieces_top,
                                    n_exact=int(ev.n_exact), invalid={k: int(v) for k, v in ev.invalid.items()},
                                    curve=tr.curve))
                    for i in range(len(tr.rew)):
                        p = tr.props[i]
                        nan3 = np.full(3, np.nan)
                        rows.append((obj, meth, seed, tr.rew[i], p["E"] if p else nan3, p["G"] if p else nan3,
                                     p["kappa"] if p else nan3, p["bound"] if p else np.nan,
                                     p["pieces"] if p else 0, tr.z[i]))
                bests = np.array([r["best"] for r in res])
                summary[obj][meth] = res
                n_ev = sum(r["n_exact"] for r in res)
                bad = {}
                for r in res:
                    for k, v in r["invalid"].items():
                        bad[k] = bad.get(k, 0) + v
                print(f"{meth:17s} best {bests.mean():.3f} ± {bests.std(ddof=1) if len(bests) > 1 else 0:.3f}"
                      f" | top-20 median {np.mean([r['top20_median'] for r in res]):.3f}"
                      f" | valid {np.mean([r['valid'] for r in res]):.2f}"
                      f" | unique top-20 {np.mean([r['unique_top20'] for r in res]):.0f}"
                      f" | > dataset max {np.mean([r['beats_dataset_max'] for r in res]):.1f}"
                      f" | surrogate overestimate (median) {np.median([r['surrogate_minus_exact_top20'] for r in res]):+.3f}"
                      f" | tensor-bound ratio max {max(r['bound_max_top20'] for r in res):.4f}"
                      f" | {time.time() - t0:.0f}s", flush=True)
                print(f"{'':17s} invalid proposals: " + (", ".join(f"{k} {100 * v / n_ev:.1f}%" for k, v in sorted(bad.items()))
                                                          or "none")
                      + f" | interpenetrating designs in top-20: {np.mean([r['interpenetrating_top20'] for r in res]):.1f}",
                      flush=True)
                if obj == "cross_kfloor":
                    print(f"{'':17s} best design: decoupling {np.mean([r['best_decoupling'] for r in res]):.1f}x "
                          f"(max {max(r['best_decoupling'] for r in res):.1f}x), kappa_x/k_s "
                          f"{np.mean([r['best_kx'] for r in res]):.4f} (floor {steer.KFLOOR}) | top-20 meeting the floor "
                          f"{100 * np.mean([r['feasible_top20'] for r in res]):.0f}%", flush=True)
                if obj in steer.TARGETS:
                    lE, lk = steer.TARGETS[obj]
                    hits, rmax = 0, 0.0
                    for r in res:
                        hits += int(r["best"] > -2 * 0.05 ** 2 and r["hit"])
                        rmax = max(rmax, r["max_E_over_kappa"])
                    print(f"{'':17s} hit within 5% in both: {hits}/{len(res)} seeds | best design kappa_33/rho "
                          f"{np.mean([r['best_k_rel'] for r in res]):.3f} (target {np.exp(lk) / rho:.3f}), E_3/kappa_33 "
                          f"{np.mean([r['best_ratio'] for r in res]):.3f} (target {np.exp(lE - lk):.3f}) | max E_3/kappa_33 "
                          f"seen {rmax:.4f}", flush=True)
    cols = list(zip(*rows))
    np.savez(os.path.join(a.out, "steer_results.npz"), objective=np.array(cols[0]), method=np.array(cols[1]),
             seed=np.array(cols[2]), reward=np.array(cols[3], float), E=np.array(cols[4]), G=np.array(cols[5]),
             kappa=np.array(cols[6]), bound_ratio=np.array(cols[7], float), pieces=np.array(cols[8], int),
             z=np.array(cols[9], np.float32))
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"\nsaved -> {a.out}")


if __name__ == "__main__":
    main()
