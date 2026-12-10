"""Train a surrogate for (kappa, C) on graphs.npz (from build_graphs.py).

Examples:
    python scripts/train_surrogate.py --graphs D/graphs.npz --model gnn_angle --targets joint --out runs/gnnA_joint
    python scripts/train_surrogate.py --graphs D/graphs.npz --model mlp --targets kappa --split basegraph --out runs/mlp_k

Targets (columns of y): 0-2 kappa_ii/rho; 3-11 C/rho at rho=0.05; 12-20 at 0.15; 21-29 at 0.30
(9 components each: C11 C12 C13 C22 C23 C33 C44 C55 C66).
Splits: topology  - unique topologies (all perturbed copies together) split 80/10/10
        basegraph - test = structures that use any of a held-out 10% of generator base graphs
        extrap    - test = top 10% of topologies by stiffness/conductivity decoupling (extrapolation)
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from trussthermo.models import build_model  # noqa: E402

TARGET_SETS = {"kappa": list(range(0, 3)), "stiff": list(range(3, 30)), "joint": list(range(0, 30))}
C_NAMES = ["C11", "C12", "C13", "C22", "C23", "C33", "C44", "C55", "C66"]
Y_NAMES = ["k11", "k22", "k33"] + [f"{c}@{r}" for r in ("0.05", "0.15", "0.30") for c in C_NAMES]
MAXDEG = 16


# ------------------------------------------------------------------ data
class Data:
    def __init__(self, path, features="desc", feat_file=None):
        z = np.load(path)
        self.node_ptr, self.edge_ptr = z["node_ptr"], z["edge_ptr"]
        self.edges, self.dvec = z["edges"], z["dvec"]
        self.desc, self.y = z["desc"], z["y"]
        if features != "desc":
            f = np.load(feat_file or os.path.join(os.path.dirname(path), "features.npz"))
            assert len(f["phys"]) == len(self.y)
            self.desc = (np.concatenate([self.desc, f["phys"]], 1) if features == "phys" else f["raw"]).astype(np.float32)
        self.topo_id, self.base_pair = z["topo_id"], z["base_pair"]
        self.N = len(self.y)

    def split(self, kind, seed):
        rng = np.random.default_rng(seed)
        if kind == "topology":
            u = rng.permutation(self.topo_id.max() + 1)
            nt = len(u)
            lab = np.empty(nt, int)
            lab[u[: int(.8 * nt)]], lab[u[int(.8 * nt): int(.9 * nt)]], lab[u[int(.9 * nt):]] = 0, 1, 2
            g = lab[self.topo_id]
        elif kind == "basegraph":
            nb = self.base_pair.max() + 1
            held = rng.random(nb) < 0.10
            test = held[self.base_pair[:, 0]] | held[self.base_pair[:, 1]]
            u = rng.permutation(self.topo_id.max() + 1)
            val_t = np.zeros(self.topo_id.max() + 1, bool)
            val_t[u[: len(u) // 9]] = True
            g = np.where(test, 2, np.where(val_t[self.topo_id], 1, 0))
        elif kind == "extrap":
            # test = topologies with the most stiffness-conductivity decoupling (top 10% of
            # mean_i E_i/kappa_ii at rho = 0.15); val = random 10% of the remaining topologies
            c = self.y[:, 12:21]
            C = np.zeros((self.N, 6, 6))
            for k, (a, b) in enumerate([(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2), (3, 3), (4, 4), (5, 5)]):
                C[:, a, b] = C[:, b, a] = c[:, k]
            E = 1.0 / np.einsum("nii->ni", np.linalg.inv(C)[:, :3, :3])
            score = (E / self.y[:, 0:3]).mean(1)
            nt = self.topo_id.max() + 1
            tscore = np.bincount(self.topo_id, score, nt) / np.bincount(self.topo_id, minlength=nt)
            test_t = tscore >= np.quantile(tscore, 0.9)
            rest = np.where(~test_t)[0]
            val_t = np.zeros(nt, bool)
            val_t[rng.choice(rest, len(rest) // 9, replace=False)] = True
            g = np.where(test_t[self.topo_id], 2, np.where(val_t[self.topo_id], 1, 0))
        else:
            raise ValueError(kind)
        return [np.where(g == k)[0] for k in range(3)]


def make_batch(D, idx):
    """Collate graphs idx into one disconnected graph (numpy, CPU)."""
    nn_ = D.node_ptr[idx + 1] - D.node_ptr[idx]
    ne_ = D.edge_ptr[idx + 1] - D.edge_ptr[idx]
    noff = np.concatenate([[0], np.cumsum(nn_)[:-1]])
    e_sel = np.concatenate([np.arange(D.edge_ptr[i], D.edge_ptr[i + 1]) for i in idx])
    e = D.edges[e_sel].astype(np.int64) + np.repeat(noff, ne_)[:, None]
    d = D.dvec[e_sel]
    edge2g = np.repeat(np.arange(len(idx)), ne_)
    src = np.concatenate([e[:, 0], e[:, 1]])
    dst = np.concatenate([e[:, 1], e[:, 0]])
    dd = np.concatenate([d, -d])
    return {"src": src, "dst": dst, "d": dd.astype(np.float32), "edge2g": np.concatenate([edge2g, edge2g]),
            "node2g": np.repeat(np.arange(len(idx)), nn_), "n_nodes": int(nn_.sum()),
            "desc": D.desc[idx], "y": D.y[idx], "idx": idx}


class Batches(torch.utils.data.Dataset):
    def __init__(self, D, ids, bs, shuffle, seed=0):
        self.D, self.ids, self.bs, self.shuffle, self.seed = D, ids, bs, shuffle, seed
        self.epoch = 0

    def set_epoch(self, e):
        self.epoch = e

    def __len__(self):
        return math.ceil(len(self.ids) / self.bs)

    def __getitem__(self, k):
        ids = self.ids
        if self.shuffle:
            ids = ids[np.random.default_rng(self.seed + self.epoch).permutation(len(ids))]
        return make_batch(self.D, ids[k * self.bs:(k + 1) * self.bs])


def to_device(b, dev, desc_mu, desc_sd, angles):
    """Move a numpy batch to the device and compute node/edge/line-graph features there."""
    t = {k: torch.as_tensor(v, device=dev) for k, v in b.items() if k not in ("n_nodes", "idx")}
    n = b["n_nodes"]
    src, dst, d = t["src"], t["dst"], t["d"]
    L = torch.linalg.norm(d, dim=1, keepdim=True)
    nv = d / L
    e_feat = torch.cat([d, L, nv**2], dim=1)
    deg = torch.zeros(n, device=dev).index_add_(0, src, torch.ones_like(src, dtype=torch.float32))
    onehot = torch.nn.functional.one_hot(deg.long().clamp(max=MAXDEG), MAXDEG + 1).float()
    s = torch.zeros(n, 3, device=dev).index_add_(0, src, d)                # sum of L*n
    w = torch.zeros(n, device=dev).index_add_(0, src, L[:, 0])
    fab = torch.zeros(n, 3, device=dev).index_add_(0, src, L * nv**2) / w[:, None]
    imb = torch.linalg.norm(s, dim=1, keepdim=True) / w[:, None]
    x_node = torch.cat([onehot, fab, imb], dim=1)
    out = {"x_node": x_node, "e_feat": e_feat, "src": src, "dst": dst, "node2g": t["node2g"],
           "edge2g": t["edge2g"], "desc": (t["desc"] - desc_mu) / desc_sd, "y": t["y"]}
    if angles:
        order = torch.argsort(src)
        s_src = src[order]
        cnt = torch.bincount(s_src, minlength=n)
        ptr = torch.cumsum(cnt, 0) - cnt
        k = cnt[s_src]                                                  # group size per edge
        a = torch.repeat_interleave(torch.arange(len(order), device=dev), k)
        start = torch.cumsum(k, 0) - k
        j = torch.arange(int(k.sum()), device=dev) - torch.repeat_interleave(start, k)
        bpos = ptr[s_src][a] + j
        keep = bpos != a
        ea, eb = order[a[keep]], order[bpos[keep]]
        out["pairs"] = torch.stack([ea, eb], dim=1)
        out["cos"] = (nv[ea] * nv[eb]).sum(1)
    return out


# ------------------------------------------------------------------ metrics
def metrics(pred, true, names):
    res = {}
    for j, nm in enumerate(names):
        p, t = pred[:, j], true[:, j]
        ss = ((t - t.mean()) ** 2).sum()
        res[nm] = {"MAE": float(np.abs(p - t).mean()), "R2": float(1 - ((p - t) ** 2).sum() / ss),
                   "MAPE_median": float(np.median(np.abs(p - t) / np.maximum(np.abs(t), 1e-12)))}
    return res


def summarize(m):
    groups = {"kappa": [n for n in m if n.startswith("k")]}
    for r in ("0.05", "0.15", "0.30"):
        groups[f"C@{r}"] = [n for n in m if n.endswith("@" + r)]
    out = {}
    for g, ns in groups.items():
        if ns:
            out[g] = {"R2_mean": float(np.mean([m[n]["R2"] for n in ns])),
                      "R2_min": float(np.min([m[n]["R2"] for n in ns])),
                      "MAPE_median_mean": float(np.mean([m[n]["MAPE_median"] for n in ns]))}
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", choices=["mlp", "gnn", "gnn_angle"], default="gnn")
    ap.add_argument("--targets", choices=list(TARGET_SETS), default="joint")
    ap.add_argument("--split", choices=["topology", "basegraph", "extrap"], default="topology")
    ap.add_argument("--use-desc", action="store_true", help="add descriptors to the GNN readout")
    ap.add_argument("--features", choices=["desc", "phys", "raw"], default="desc",
                    help="MLP input: 25 descriptors | descriptors + rigidity/spectral physics | raw 27-node octant encoding")
    ap.add_argument("--feat-file", default=None, help="features.npz from build_features.py (default: next to graphs)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--max-train", type=int, default=None, help="subsample the training set")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    D = Data(args.graphs, args.features, args.feat_file)
    tr, va, te = D.split(args.split, args.seed)
    if args.max_train and len(tr) > args.max_train:
        tr = np.random.default_rng(args.seed).choice(tr, args.max_train, replace=False)
    cols = TARGET_SETS[args.targets]
    names = [Y_NAMES[c] for c in cols]
    y_mu = D.y[tr][:, cols].mean(0)
    y_sd = D.y[tr][:, cols].std(0) + 1e-12
    desc_mu = torch.tensor(D.desc[tr].mean(0), device=dev)
    desc_sd = torch.tensor(D.desc[tr].std(0) + 1e-6, device=dev)
    ymu_t, ysd_t = torch.tensor(y_mu, device=dev), torch.tensor(y_sd, device=dev)
    angles = args.model == "gnn_angle"
    print(f"device {dev} | train {len(tr)} val {len(va)} test {len(te)} | model {args.model} "
          f"targets {args.targets} ({len(cols)}) split {args.split}", flush=True)

    model = build_model(args.model, d_node=MAXDEG + 1 + 4, d_edge=7, d_desc=D.desc.shape[1],
                        n_out=len(cols), hidden=args.hidden, layers=args.layers, use_desc=args.use_desc).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    tr_set = Batches(D, tr, args.bs, True, args.seed)
    steps = args.epochs * len(tr_set)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    loader = lambda ds: torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False,  # noqa: E731
                                                    num_workers=args.workers, persistent_workers=False)

    def predict(ids):
        model.eval()
        P = []
        with torch.no_grad():
            for b in loader(Batches(D, ids, 1024, False)):
                bt = to_device(b, dev, desc_mu, desc_sd, angles)
                P.append((model(bt) * ysd_t + ymu_t).cpu().numpy())
        model.train()
        return np.concatenate(P)

    best, hist, start_ep = np.inf, [], 0
    ckpt = os.path.join(args.out, "last.pt")
    if os.path.exists(ckpt):                      # resume after a walltime limit or preemption
        st = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])  # noqa: E702
        best, hist, start_ep = st["best"], st["hist"], st["epoch"]
        print(f"resumed from epoch {start_ep} (best val {best:.4f})", flush=True)
    t0 = time.time() - (hist[-1]["time_s"] if hist else 0.0)
    for ep in range(start_ep, args.epochs):
        tr_set.set_epoch(ep)
        tot, nb = 0.0, 0
        for b in loader(tr_set):
            bt = to_device(b, dev, desc_mu, desc_sd, angles)
            yt = (bt["y"][:, cols] - ymu_t) / ysd_t
            loss = torch.nn.functional.mse_loss(model(bt), yt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += loss.item()
            nb += 1
        pv = predict(va)
        vloss = float((((pv - D.y[va][:, cols]) / y_sd) ** 2).mean())
        hist.append({"epoch": ep + 1, "train_loss": tot / nb, "val_loss": vloss, "time_s": time.time() - t0})
        flag = ""
        if vloss < best:
            best = vloss
            torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))
            flag = " *"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "best": best, "hist": hist, "epoch": ep + 1}, ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)
        print(f"epoch {ep + 1:3d}  train {tot / nb:.4f}  val {vloss:.4f}  {time.time() - t0:7.0f}s{flag}", flush=True)

    if os.path.exists(os.path.join(args.out, "result.json")):
        print("result.json already exists; nothing to do")
        return
    model.load_state_dict(torch.load(os.path.join(args.out, "best.pt"), map_location=dev, weights_only=True))
    pt = predict(te)
    m = metrics(pt, D.y[te][:, cols], names)
    summ = summarize(m)
    np.savez_compressed(os.path.join(args.out, "test_pred.npz"), idx=te, pred=pt, true=D.y[te][:, cols],
                        names=np.array(names))
    with open(os.path.join(args.out, "result.json"), "w") as f:
        json.dump({"args": vars(args), "n_params": n_par, "summary": summ, "per_target": m, "history": hist}, f,
                  indent=1)
    print(f"\nTEST ({args.split} split, {len(te)} structures, {n_par} params)")
    for g, v in summ.items():
        print(f"  {g:8s} R2 mean {v['R2_mean']:.4f}  min {v['R2_min']:.4f}  median rel.err {v['MAPE_median_mean']:.4f}")


if __name__ == "__main__":
    main()
