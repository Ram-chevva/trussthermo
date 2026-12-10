"""Check the pretrained Zheng et al. VAE on the ETH data it was trained on (CPU is enough).

1. ordering: do ETH node positions equal ptb2nodes(node offsets) in the models/utils.py ordering?
2. reconstruction: encode -> decode accuracy of adjacency and node offsets
3. their stiffness predictor C(z) vs the ETH labels (R2)
4. structure statistics: ETH vs our generated set (to quantify the distribution difference)
5. random latents near the data: validity of decoded structures

Example:
    python scripts/vae_check.py --eth data/eth/raw/data --ours data/gen1M \
        --weights vae_weights
"""
import argparse
import os
import sys

import numpy as np
import torch
from scipy import sparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from trussthermo import zheng_vae as zv  # noqa: E402
from trussthermo.geometry import is_connected, zheng_to_periodic  # noqa: E402

NN = 27


def r2(p, y):
    return 1 - ((p - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def octant_stats(adj_csr, idx):
    e, n = [], []
    for i in idx:
        a = adj_csr[i * NN:(i + 1) * NN].toarray()
        s = (a + a.T) > 0
        e.append(s[np.triu_indices(NN, 1)].sum())
        n.append(s.any(1).sum())
    return np.median(e), np.median(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eth", required=True)
    ap.add_argument("--ours", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--n", type=int, default=5000)
    a = ap.parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    vae, cm = zv.load(os.path.join(a.weights, "best_model.pt"), os.path.join(a.weights, "best_c_model.pt"))

    adj = sparse.load_npz(os.path.join(a.eth, "adjacency-matrix.npz")).tocsr()
    pos = sparse.load_npz(os.path.join(a.eth, "node-position.npz")).toarray()
    off = sparse.load_npz(os.path.join(a.eth, "node-offset.npz")).toarray()
    C = np.loadtxt(os.path.join(a.eth, "stiffness-vec.csv"), delimiter=",")
    N = adj.shape[0] // NN
    idx = np.sort(rng.choice(N, a.n, replace=False))

    # 1. ordering
    err = max(np.abs(zv.ptb2nodes(off[i * NN:(i + 1) * NN]) - pos[i * NN:(i + 1) * NN]).max() for i in idx[:500])
    print(f"1. ETH positions vs ptb2nodes(offsets), utils ordering: max |diff| = {err:.2e}")

    # 2. reconstruction
    A_in, X_in = [], []
    for i in idx:
        av, xv = zv.from_octant(adj[i * NN:(i + 1) * NN].toarray(), off[i * NN:(i + 1) * NN])
        A_in.append(av)
        X_in.append(xv)
    A_in, X_in = torch.tensor(np.array(A_in)), torch.tensor(np.array(X_in))
    with torch.no_grad():
        mu = vae.encode_mu(A_in, X_in)
        ar, xr = vae.decode(mu)
        cp = cm(mu).numpy()
    ent = ((ar > 0.5).float() == A_in).float()
    print(f"2. reconstruction on {a.n} ETH structures: adjacency entries {float(ent.mean()):.4f}, "
          f"exact adjacency {float(ent.all(1).float().mean()):.3f}, offsets MAE {float((xr - X_in).abs().mean()):.4f}")
    print(f"   struts per octant true {float(A_in.sum(1).mean()):.1f} reconstructed {float((ar > 0.5).float().sum(1).mean()):.1f}")
    print(f"   latent: mean |mu| {float(mu.abs().mean()):.3f}, per-dim std median {float(mu.std(0).median()):.3f}")

    # 3. their predictor
    np.set_printoptions(precision=3, suppress=True, linewidth=160)
    print(f"3. their C(z) vs ETH labels, R2 per component (C11..C66): {r2(cp, C[idx])}")

    # 4. dataset statistics
    ours_adj = sparse.load_npz(os.path.join(a.ours, "adjacency-matrix.npz")).tocsr()
    io = rng.choice(ours_adj.shape[0] // NN, a.n, replace=False)
    e1, n1 = octant_stats(adj, idx)
    e2, n2 = octant_stats(ours_adj, io)
    print(f"4. octant struts / used nodes (median): ETH {e1:.0f} / {n1:.0f}   ours {e2:.0f} / {n2:.0f}")

    # 5. sampling around the data: mu + sigma * noise, with sigma = per-dim std of the encoded data
    sd = mu.std(0)
    for scale in (0.0, 0.5, 1.0):
        zs = mu[:1000] + scale * sd * torch.randn(1000, zv.LATENT)
        with torch.no_grad():
            adr, xdr = vae.decode(zs)
        ok = 0
        for k in range(len(zs)):
            A, P = zv.to_octant(adr[k].numpy(), xdr[k].numpy())
            if A.sum() and is_connected(zheng_to_periodic(A, P)):
                ok += 1
        print(f"5. decode(mu + {scale} * std * noise): connected periodic trusses {ok}/1000")


if __name__ == "__main__":
    main()
