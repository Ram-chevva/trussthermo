"""Surrogate models for (kappa, C) of periodic trusses. Pure PyTorch (>= 2.0), no PyG/DGL.

Batch format (see GraphBatch in train script):
    x_node   (n, Fn)   node features
    src, dst (m,)      directed edges (both directions of every strut)
    e_feat   (m, Fe)   edge features
    node2g   (n,)      graph index of each node
    desc     (B, D)    standardized descriptors (used by the MLP baseline and optional GNN readout)
    pairs    (p, 2)    optional line-graph pairs (edge a, edge b) sharing a source node, and cos (p,)

Models
    DescMLP   : MLP on physics descriptors only
    MPNN      : edge-conditioned message passing (CGCNN-like), sum/mean/max readout
    MPNNAngle : MPNN whose edge states are also updated by line-graph messages carrying the
                angle between struts that meet at a node (ALIGNN-like)
"""
import torch
import torch.nn as nn


def mlp(sizes, act=nn.SiLU, last_act=False):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or last_act:
            layers.append(act())
    return nn.Sequential(*layers)


def scatter_sum(x, index, n):
    out = torch.zeros((n,) + x.shape[1:], dtype=x.dtype, device=x.device)
    return out.index_add_(0, index, x)


def scatter_max(x, index, n):
    out = torch.full((n,) + x.shape[1:], -1e30, dtype=x.dtype, device=x.device)
    idx = index.view(-1, *([1] * (x.dim() - 1))).expand_as(x)
    return out.scatter_reduce(0, idx, x, reduce="amax", include_self=True)


class DescMLP(nn.Module):
    def __init__(self, d_desc, n_out, hidden=256, depth=4, **_):
        super().__init__()
        self.net = mlp([d_desc] + [hidden] * depth + [n_out])

    def forward(self, b):
        return self.net(b["desc"])


class MPLayer(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.msg = mlp([3 * h, h, h])
        self.upd = mlp([2 * h, h, h])
        self.norm = nn.LayerNorm(h)

    def forward(self, hn, he, src, dst):
        m = self.msg(torch.cat([hn[src], hn[dst], he], dim=1))
        agg = scatter_sum(m, src, hn.shape[0])
        return self.norm(hn + self.upd(torch.cat([hn, agg], dim=1)))


class EdgeLayer(nn.Module):
    """Line-graph update: edge a receives messages from edges b leaving the same node, with angle."""

    def __init__(self, h, n_rbf=8):
        super().__init__()
        self.n_rbf = n_rbf
        self.msg = mlp([2 * h + n_rbf, h, h])
        self.upd = mlp([2 * h, h, h])
        self.norm = nn.LayerNorm(h)

    def forward(self, he, pairs, cos):
        centers = torch.linspace(-1, 1, self.n_rbf, device=cos.device)
        rbf = torch.exp(-((cos[:, None] - centers) ** 2) / 0.08)
        m = self.msg(torch.cat([he[pairs[:, 0]], he[pairs[:, 1]], rbf], dim=1))
        agg = scatter_sum(m, pairs[:, 0], he.shape[0])
        return self.norm(he + self.upd(torch.cat([he, agg], dim=1)))


class MPNN(nn.Module):
    def __init__(self, d_node, d_edge, d_desc, n_out, hidden=128, layers=4, use_desc=False,
                 angles=False, **_):
        super().__init__()
        self.use_desc, self.angles = use_desc, angles
        self.node_in = mlp([d_node, hidden, hidden])
        self.edge_in = mlp([d_edge, hidden, hidden])
        self.mp = nn.ModuleList([MPLayer(hidden) for _ in range(layers)])
        self.el = nn.ModuleList([EdgeLayer(hidden) for _ in range(layers)]) if angles else None
        self.edge_out = mlp([3 * hidden, hidden, hidden])
        r_in = 4 * hidden + (d_desc if use_desc else 0)
        self.head = mlp([r_in, 2 * hidden, hidden, n_out])

    def forward(self, b):
        hn, he = self.node_in(b["x_node"]), self.edge_in(b["e_feat"])
        src, dst = b["src"], b["dst"]
        for k, layer in enumerate(self.mp):
            if self.angles:
                he = self.el[k](he, b["pairs"], b["cos"])
            hn = layer(hn, he, src, dst)
        B = b["desc"].shape[0]
        n_per = scatter_sum(torch.ones_like(b["node2g"], dtype=hn.dtype)[:, None], b["node2g"], B)
        g_sum = scatter_sum(hn, b["node2g"], B)
        g_max = scatter_max(hn, b["node2g"], B)
        e_state = self.edge_out(torch.cat([hn[src], hn[dst], he], dim=1))
        e_sum = scatter_sum(e_state, b["edge2g"], B)
        parts = [g_sum / n_per, g_max, g_sum / 50.0, e_sum / 100.0]
        if self.use_desc:
            parts.append(b["desc"])
        return self.head(torch.cat(parts, dim=1))


def build_model(name, d_node, d_edge, d_desc, n_out, **kw):
    if name == "mlp":
        return DescMLP(d_desc, n_out, **kw)
    if name == "gnn":
        return MPNN(d_node, d_edge, d_desc, n_out, angles=False, **kw)
    if name == "gnn_angle":
        return MPNN(d_node, d_edge, d_desc, n_out, angles=True, **kw)
    raise ValueError(name)
