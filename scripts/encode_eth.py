"""Encode every ETH structure with the pretrained VAE and attach our exact labels (rho = 0.15).

Output eth_latent.npz: mu (N, 48) posterior means; y (N, 9) = [log E_1..3/rho, log kappa_11..33/rho, log G_23,31,12/rho];
recon_ok (N,) exact adjacency reconstruction flag.
Example:
    python scripts/encode_eth.py --eth data/eth --weights vae_weights
(--eth holds raw/data/{adjacency-matrix,node-offset}.npz, kappa.npz and stiffness_rho0.15.npz)
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from scipy import sparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from trussthermo import zheng_vae as zv  # noqa: E402

NN = 27


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eth", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--raw", default=None, help="dir with adjacency/node-offset (default ETH/raw/data)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch", type=int, default=20000)
    a = ap.parse_args()
    raw = a.raw or os.path.join(a.eth, "raw", "data")
    out = a.out or os.path.join(a.eth, "eth_latent.npz")
    t0 = time.time()
    vae, _ = zv.load(os.path.join(a.weights, "best_model.pt"))
    adj = sparse.load_npz(os.path.join(raw, "adjacency-matrix.npz")).tocsr()
    off = sparse.load_npz(os.path.join(raw, "node-offset.npz")).toarray()
    N = adj.shape[0] // NN
    K = np.load(os.path.join(a.eth, "kappa.npz"))
    S = np.load(os.path.join(a.eth, "stiffness_rho0.15.npz"))
    assert (K["idx"] == np.arange(N)).all() and (S["idx"] == np.arange(N)).all()
    rho = float(S["rho"])
    E = 1.0 / np.einsum("nii->ni", np.linalg.inv(S["C"]))[:, :3]
    kap = np.einsum("nii->ni", K["kappa"])
    G = np.einsum("nii->ni", S["C"])[:, 3:]
    y = np.concatenate([np.log(E / rho), np.log(kap / rho), np.log(G / rho)], 1).astype(np.float32)
    mu = np.zeros((N, zv.LATENT), np.float32)
    ok = np.zeros(N, bool)
    iu = (zv.A_ROW, zv.A_COL)
    for s in range(0, N, a.batch):
        e = min(N, s + a.batch)
        A = adj[s * NN:e * NN].toarray().reshape(-1, NN, NN)
        A = ((A + A.transpose(0, 2, 1)) > 0).astype(np.float32)
        av = torch.tensor(A[:, iu[0], iu[1]])
        xv = torch.tensor(off[s * NN:e * NN].reshape(-1, NN, 3)[:, zv.X_ROW, zv.X_COL], dtype=torch.float32)
        with torch.no_grad():
            m = vae.encode_mu(av, xv)
            ar, _ = vae.decode(m)
        mu[s:e] = m.numpy()
        ok[s:e] = ((ar > 0.5).float() == av).all(1).numpy()
    np.savez(out, mu=mu, y=y, recon_ok=ok, y_names=np.array(["logE1", "logE2", "logE3", "logk11", "logk22", "logk33", "logG23", "logG31", "logG12"]))
    print(f"encoded {N} structures in {time.time() - t0:.0f}s -> {out}")
    print(f"exact adjacency reconstruction {ok.mean():.4f}   finite labels {np.isfinite(y).all()}")


if __name__ == "__main__":
    main()
