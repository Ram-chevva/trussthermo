"""Best and worst steered designs per objective, decoded to octant form with their strut-model properties.

Reads steer_v3/<objective>/steer_results.npz and steer_v3_ppo/<objective>/steer_results.npz (every exactly evaluated
design; all finite rewards are valid 3D-spanning trusses), ranks by exact reward and keeps the first `--k` designs
with distinct topologies from the top and from the bottom.

Example:
    python scripts/export_extremes.py --runs runs --weights vae_weights \
        --out runs/extremes.npz
Output keys per objective O and end X in (top, bottom): O|X|adj, O|X|pos, O|X|reward, O|X|E, O|X|G, O|X|kappa,
O|X|bound, O|X|method, O|X|seed
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from trussthermo import zheng_vae as zv  # noqa: E402

TRIU = np.triu_indices(zv.NN, 1)


def load(runs, obj):
    parts = [np.load(p) for p in (os.path.join(runs, r, obj, "steer_results.npz") for r in ("steer_v3", "steer_v3_ppo"))
             if os.path.exists(p)]
    keys = ("method", "seed", "reward", "E", "G", "kappa", "bound_ratio", "z")
    out = {k: np.concatenate([P[k] for P in parts]) for k in keys}
    mine = np.concatenate([P["objective"] == obj for P in parts]) & np.isfinite(out["reward"])
    return {k: v[mine] for k, v in out.items()}


def distinct(vae, Z, order, k, chunk=200):
    picked, octs, seen = [], [], set()
    for s0 in range(0, len(order), chunk):
        idx = order[s0:s0 + chunk]
        with torch.no_grad():
            adj, x = vae.decode(torch.as_tensor(Z[idx], dtype=torch.float32))
        for i, a, b in zip(idx, adj.numpy(), x.numpy()):
            A, P = zv.to_octant(a, b)
            key = np.packbits(((A + A.T) > 0)[TRIU]).tobytes()
            if key in seen or A.sum() == 0:
                continue
            seen.add(key)
            picked.append(int(i))
            octs.append((A, P))
            if len(picked) == k:
                return picked, octs
    return picked, octs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args()
    torch.set_num_threads(4)
    vae, _ = zv.load(os.path.join(a.weights, "best_model.pt"))
    out = {}
    for obj in ("shear_efficiency", "cross_decoupled"):
        R = load(a.runs, obj)
        for end, order in (("top", np.argsort(-R["reward"], kind="stable")), ("bottom", np.argsort(R["reward"], kind="stable"))):
            picked, octs = distinct(vae, R["z"], order, a.k)
            key = f"{obj}|{end}"
            out[key + "|adj"] = np.array([o[0] for o in octs])
            out[key + "|pos"] = np.array([o[1] for o in octs])
            for f, src in (("reward", "reward"), ("E", "E"), ("G", "G"), ("kappa", "kappa"), ("bound", "bound_ratio"),
                           ("method", "method"), ("seed", "seed")):
                out[f"{key}|{f}"] = R[src][picked]
            print(f"{obj} {end}: {len(picked)} distinct designs of {len(R['reward'])}, rewards "
                  f"{R['reward'][picked[0]]:.3f} .. {R['reward'][picked[-1]]:.3f}, methods "
                  f"{ {str(m): int(c) for m, c in zip(*np.unique(R['method'][picked], return_counts=True))} }", flush=True)
    np.savez_compressed(a.out, **out)
    print(f"saved -> {a.out} ({os.path.getsize(a.out) / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
