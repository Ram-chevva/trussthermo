"""Best structures of the ETH dataset per objective, as design files for scripts/voxel_designs.py.

For a fair comparison with the steered designs at the voxel (solid-strut) level: rank the ETH structures by the
strut-model objective (from the labels in eth_latent.npz), decode the encodings of the exactly reconstructed ones,
recompute the objective with the exact solvers as a check, and save the top `--top` valid ones.

Example:
    python scripts/export_eth_best.py --latent eth/eth_latent.npz --weights vae_weights --out runs/steer_v3 --top 20
Output: <out>/designs_eth_shear.npz, <out>/designs_eth_cross.npz (adj, pos, objective, method="eth", reward)
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from trussthermo import steer  # noqa: E402
from trussthermo import zheng_vae as zv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(4)
    vae, _ = zv.load(os.path.join(a.weights, "best_model.pt"))
    d = np.load(a.latent)
    Y, mu, ok = d["y"], d["mu"].astype(np.float32), d["recon_ok"]
    rho = steer.RHO
    for obj, tag in (("shear_efficiency", "shear"), ("cross_decoupled", "cross")):
        r = steer.objective(obj, rho * np.exp(Y[:, :3]), rho * np.exp(Y[:, 3:6]), rho * np.exp(Y[:, 6:]))
        idx = np.where(ok)[0]
        order = idx[np.argsort(-r[idx], kind="stable")][: 5 * a.top]
        with torch.no_grad():
            adj, x = vae.decode(torch.as_tensor(mu[order]))
        keep, octs, rec = [], [], []
        for i, aa, xx in zip(order, adj.numpy(), x.numpy()):
            A, P = zv.to_octant(aa, xx)
            p = steer.exact_props((A, P))
            if isinstance(p, str):
                continue
            keep.append(i)
            octs.append((A, P))
            rec.append(float(steer.objective(obj, p["E"], p["kappa"], p["G"])))
            if len(keep) == a.top:
                break
        keep, rec = np.array(keep), np.array(rec)
        np.savez(os.path.join(a.out, f"designs_eth_{tag}.npz"), adj=np.array([o[0] for o in octs]),
                 pos=np.array([o[1] for o in octs]), objective=np.array([obj] * len(keep)),
                 method=np.array(["eth"] * len(keep)), reward=rec, eth_index=keep)
        print(f"{obj}: top {len(keep)} ETH structures (reconstructed exactly: {int(ok.sum())} of {len(ok)}); "
              f"objective from labels {r[keep[0]]:.4f} .. {r[keep[-1]]:.4f}, recomputed {rec[0]:.4f} .. {rec[-1]:.4f}, "
              f"max |difference| {np.abs(rec - r[keep]).max():.2e}")


if __name__ == "__main__":
    main()
