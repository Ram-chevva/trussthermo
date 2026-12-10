"""Train the latent property surrogate z -> [log E_i/rho, log kappa_ii/rho, log G_i/rho] (used by the gradient and
surrogate-reward policy methods of Q3). Random 90/5/5 split of the encoded ETH structures.

Example: python scripts/train_latent_surrogate.py --latent data/eth/eth_latent.npz --out runs/latent_surr
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from trussthermo.steer import OBJECTIVES, LatentSurrogate, objective  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = np.load(a.latent)
    Z, Y = d["mu"], d["y"]
    perm = np.random.default_rng(a.seed).permutation(len(Z))
    n = len(Z)
    tr, va, te = perm[: int(.9 * n)], perm[int(.9 * n): int(.95 * n)], perm[int(.95 * n):]
    m = LatentSurrogate().to(dev)
    m.z_mu.copy_(torch.tensor(Z[tr].mean(0)))
    m.z_sd.copy_(torch.tensor(Z[tr].std(0) + 1e-6))
    m.y_mu.copy_(torch.tensor(Y[tr].mean(0)))
    m.y_sd.copy_(torch.tensor(Y[tr].std(0) + 1e-6))
    Zt, Yt = torch.tensor(Z, device=dev), torch.tensor(Y, device=dev)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-5)
    steps = a.epochs * int(np.ceil(len(tr) / a.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)
    best, rng = 1e9, np.random.default_rng(a.seed)

    def mse(idx):
        with torch.no_grad():
            out = torch.cat([m(Zt[idx[i:i + 65536]]) for i in range(0, len(idx), 65536)])
        return (((out - Yt[idx]) / m.y_sd) ** 2).mean().item(), out.cpu().numpy()

    for ep in range(a.epochs):
        m.train()
        p = rng.permutation(tr)
        for i in range(0, len(p), a.bs):
            b = p[i:i + a.bs]
            loss = (((m(Zt[b]) - Yt[b]) / m.y_sd) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        m.eval()
        v, _ = mse(va)
        if v < best:
            best = v
            torch.save(m.state_dict(), os.path.join(a.out, "latent_surrogate.pt"))
        if ep % 10 == 9 or ep == a.epochs - 1:
            print(f"epoch {ep + 1}: val normalized MSE {v:.4f}", flush=True)
    m.load_state_dict(torch.load(os.path.join(a.out, "latent_surrogate.pt"), map_location=dev, weights_only=True))
    _, P = mse(te)
    Yte = Y[te]
    r2 = 1 - ((P - Yte) ** 2).sum(0) / ((Yte - Yte.mean(0)) ** 2).sum(0)
    res = {"R2": dict(zip([str(s) for s in d["y_names"]], np.round(r2, 4).tolist()))}
    for obj in OBJECTIVES:
        t = objective(obj, np.exp(Yte[:, :3]), np.exp(Yte[:, 3:6]), np.exp(Yte[:, 6:]))
        p = objective(obj, np.exp(P[:, :3]), np.exp(P[:, 3:6]), np.exp(P[:, 6:]))
        res[f"R2_{obj}"] = round(float(1 - ((p - t) ** 2).sum() / ((t - t.mean()) ** 2).sum()), 4)
    with open(os.path.join(a.out, "result.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
