"""Re-check earlier steering results with the 3D-spanning test (trussthermo.topology).

For every (objective, method): share of non-spanning designs among the top-50 unique designs and among a random
sample of valid-by-old-rules designs, and the best reward overall vs the best reward of a 3D-spanning design.

Example: python scripts/audit_validity.py --steer runs/steer_v2/steer_results.npz --weights vae_weights
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from trussthermo import zheng_vae as zv  # noqa: E402
from trussthermo.geometry import zheng_to_periodic  # noqa: E402
from trussthermo.steer import check_valid  # noqa: E402


def status(vae, z):
    """'ok', 'interpenetrating' or the invalid reason, for each latent in z."""
    with torch.no_grad():
        adj, x = vae.decode(torch.as_tensor(np.asarray(z, np.float32)))
    out, keys = [], []
    for a, b in zip(adj.numpy(), x.numpy()):
        A, P = zv.to_octant(a, b)
        keys.append(np.packbits(((A + A.T) > 0)[np.triu_indices(zv.NN, 1)]).tobytes())
        bad, pieces = check_valid(zheng_to_periodic(A, P)) if A.sum() else ("empty", 0)
        out.append(bad or ("interpenetrating" if pieces > 1 else "ok"))
    return out, keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steer", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--sample", type=int, default=500)
    a = ap.parse_args()
    torch.set_num_threads(1)
    R = np.load(a.steer)
    vae, _ = zv.load(os.path.join(a.weights, "best_model.pt"))
    rng = np.random.default_rng(0)
    print(f"{'objective':22s} {'method':17s} {'non-spanning: top-50':>21s} {'random valid':>13s} "
          f"{'best reward (old)':>18s} {'best spanning':>14s}  top-1 status")
    for obj in np.unique(R["objective"]):
        for meth in np.unique(R["method"]):
            m = np.where((R["objective"] == obj) & (R["method"] == meth) & np.isfinite(R["reward"]))[0]
            if len(m) == 0:
                continue
            order = m[np.argsort(-R["reward"][m])]
            top, seen, best_ok, first = [], set(), np.nan, None
            for s0 in range(0, min(len(order), 2000), 250):
                chunk = order[s0:s0 + 250]
                st, keys = status(vae, R["z"][chunk])
                for i, s, k in zip(chunk, st, keys):
                    if first is None:
                        first = s
                    if s in ("ok", "interpenetrating") and np.isnan(best_ok):
                        best_ok = R["reward"][i]
                    if k not in seen and len(top) < a.top:
                        seen.add(k)
                        top.append(s)
                if len(top) >= a.top and np.isfinite(best_ok):
                    break
            samp = rng.choice(m, size=min(a.sample, len(m)), replace=False)
            st_s, _ = status(vae, R["z"][samp])
            bad_top = np.mean([s not in ("ok", "interpenetrating") for s in top])
            bad_s = np.mean([s not in ("ok", "interpenetrating") for s in st_s])
            print(f"{obj:22s} {meth:17s} {100 * bad_top:20.0f}% {100 * bad_s:12.1f}% "
                  f"{R['reward'][order[0]]:18.3g} {best_ok:14.3f}  {first}", flush=True)


if __name__ == "__main__":
    main()
