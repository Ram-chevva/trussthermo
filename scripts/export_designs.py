"""Decode the best steered designs (unique topologies) for full-3D checks and inspection.

Example: python scripts/export_designs.py --steer runs/steer/steer_results.npz --weights vae_weights --out runs/steer/designs.npz
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from trussthermo import zheng_vae as zv  # noqa: E402
from trussthermo.geometry import zheng_to_periodic  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steer", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--objectives", nargs="+", default=["shear_efficiency", "cross_decoupled"])
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args()
    R = np.load(a.steer)
    vae, _ = zv.load(os.path.join(a.weights, "best_model.pt"))
    out = {k: [] for k in ("adj", "pos", "objective", "method", "reward")}
    np.set_printoptions(precision=3, suppress=True)
    for obj in a.objectives:
        m = (R["objective"] == obj) & np.isfinite(R["reward"])
        idx = np.where(m)[0][np.argsort(-R["reward"][m])]
        seen, picked = set(), []
        for i in idx:
            with torch.no_grad():
                ad, x = vae.decode(torch.as_tensor(R["z"][i][None]))
            A, P = zv.to_octant(ad[0].numpy(), x[0].numpy())
            key = np.packbits(A[np.triu_indices(zv.NN, 1)] > 0).tobytes()
            if key in seen:
                continue
            seen.add(key)
            picked.append(i)
            for k, v in (("adj", A), ("pos", P), ("objective", obj), ("method", R["method"][i]), ("reward", R["reward"][i])):
                out[k].append(v)
            if len(picked) == a.top:
                break
        print(f"\n{obj}: top {len(picked)} unique designs, exact reward {R['reward'][picked].round(3)}")
        print("  by method:", {str(mm): int((R['method'][picked] == mm).sum()) for mm in np.unique(R['method'][picked])})
        for j, i in enumerate(picked[:5]):
            t = zheng_to_periodic(out["adj"][-len(picked) + j], out["pos"][-len(picked) + j])
            L = np.linalg.norm(t.d, axis=1)
            n = t.d / L[:, None]
            F2 = (L[:, None, None] * n[:, :, None] * n[:, None, :]).sum(0) / L.sum()
            yz = L[(np.abs(n[:, 0]) < 0.2) & (np.abs(n[:, 1]) > 0.5) & (np.abs(n[:, 2]) > 0.5)].sum() / L.sum()
            print(f"  #{j + 1} ({R['method'][i]}): {len(t.edges)} struts, {len(t.pos)} nodes, length-weighted "
                  f"orientation diag {np.diag(F2)}, fraction of length along yz diagonals {yz:.2f}")
    np.savez(a.out, adj=np.array(out["adj"]), pos=np.array(out["pos"]), objective=np.array(out["objective"]),
             method=np.array(out["method"]), reward=np.array(out["reward"], float))
    print(f"\nsaved {len(out['adj'])} designs -> {a.out}")


if __name__ == "__main__":
    main()
