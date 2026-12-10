"""Standalone loader/decoder for the pretrained truss VAE of Zheng, Karapiperis, Kumar & Kochmann,
Nat. Commun. 14, 7563 (2023), https://github.com/li-zhengz/UnifyingTrussDesignSpace (MIT licence).

Architecture re-implemented from models/model.py (layer names kept so the released state_dict loads as is);
their models/parameters.py loads the full dataset at import, so it is not used.
Weights: results/best_model.pt from commit 63b6b52 (the file at HEAD is empty), results/best_c_model.pt.

Latent z (48) = [a (8) | ax (32) | x (8)]; adjacency decoder reads z[:40], node-offset decoder reads z[8:].
Decoded adjacency: 378 = upper triangle (with diagonal) of the 27x27 octant adjacency, threshold 0.5.
Decoded offsets: 27 values on the perturbable (node, axis) slots, mapped to positions with their ptb2nodes.
Node ordering is the one of models/utils.py (x and y swapped relative to dataGeneration/nodesInit.csv).
"""
import numpy as np
import torch
import torch.nn as nn

A_DIM, AX_DIM, X_DIM = 8, 32, 8
LATENT = A_DIM + AX_DIM + X_DIM
NN = 27
ADJ_DIM = NN * (NN + 1) // 2      # 378
PTB_DIM = 27
A_ROW, A_COL = np.triu_indices(NN)

NODES_INIT = np.array([
    [0, 0, 0], [0, .5, 0], [0, 1, 0], [.5, 1, 0], [.5, .5, 0], [.5, 0, 0], [1, 0, 0], [1, .5, 0], [1, 1, 0],
    [0, 0, .5], [0, .5, .5], [0, 1, .5], [.5, 1, .5], [.5, .5, .5], [.5, 0, .5], [1, 0, .5], [1, .5, .5], [1, 1, .5],
    [0, 0, 1], [0, .5, 1], [0, 1, 1], [.5, 1, 1], [.5, .5, 1], [.5, 0, 1], [1, 0, 1], [1, .5, 1], [1, 1, 1]], float)
X_EDGE, Y_EDGE, Z_EDGE = [3, 5, 21, 23], [1, 7, 19, 25], [9, 11, 15, 17]
XY_FACE, XZ_FACE, YZ_FACE, BODY = [4, 22], [12, 14], [10, 16], [13]

# perturbable (node, axis) slots, in np.nonzero order of the training-data mask
_MASK = np.zeros((NN, 3))
for n in X_EDGE:
    _MASK[n, 0] = 1
for n in Y_EDGE:
    _MASK[n, 1] = 1
for n in Z_EDGE:
    _MASK[n, 2] = 1
for n in XY_FACE:
    _MASK[n, [0, 1]] = 1
for n in YZ_FACE:
    _MASK[n, [1, 2]] = 1
for n in XZ_FACE:
    _MASK[n, [0, 2]] = 1
for n in BODY:
    _MASK[n, :] = 1
X_ROW, X_COL = np.nonzero(_MASK)
assert len(X_ROW) == PTB_DIM


def _lin(i, o, bias=True):
    return nn.Linear(i, o, bias=bias)


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        d = [512, 512, 512, 128]
        self.en_adj_fc1, self.en_adj_fc2 = _lin(ADJ_DIM, d[0]), _lin(d[0], d[1])
        self.en_adj_fc3, self.en_adj_fc4 = _lin(d[1], d[2]), _lin(d[2], d[3])
        self.en_adj_fc5 = _lin(d[3], A_DIM + AX_DIM)
        self.adj_fc_mu, self.adj_fc_std = _lin(A_DIM + AX_DIM, A_DIM + AX_DIM), _lin(A_DIM + AX_DIM, A_DIM + AX_DIM)
        xh = [PTB_DIM, 640, 640, 640, 512, AX_DIM + X_DIM]
        for k in range(5):
            setattr(self, f"en_x_fc{k + 1}", _lin(xh[k], xh[k + 1]))
        self.x_fc_mu, self.x_fc_std = _lin(AX_DIM + X_DIM, AX_DIM + X_DIM), _lin(AX_DIM + X_DIM, AX_DIM + X_DIM)
        self.adj_de_fc, self.x_de_fc = _lin(24, 128), _lin(24, 128)      # unused, present in the checkpoint
        self.de_adj_fc1, self.de_adj_fc2 = _lin(A_DIM + AX_DIM, d[3]), _lin(d[3], d[2])
        self.de_adj_fc3, self.de_adj_fc4, self.de_adj_fc5 = _lin(d[2], d[1]), _lin(d[1], d[0]), _lin(d[0], ADJ_DIM)
        dh = [X_DIM + AX_DIM, 640, 640, 512, 256, PTB_DIM]
        for k in range(5):
            setattr(self, f"de_x_fc{k + 1}", _lin(dh[k], dh[k + 1]))
        self.act = nn.ReLU()

    def _mlp(self, prefix, h, n=5):
        for k in range(1, n + 1):
            h = getattr(self, f"{prefix}{k}")(h)
            if k < n:
                h = self.act(h)
        return h

    def encode_mu(self, adj_vec, x_vec):
        """Deterministic encoding (posterior mean), combined exactly as in the original encoder."""
        a = self._mlp("en_adj_fc", adj_vec)
        x = self._mlp("en_x_fc", x_vec)
        am, xm = self.adj_fc_mu(a), self.x_fc_mu(x)
        return torch.cat([am[:, :A_DIM], 0.5 * (am[:, A_DIM:] + xm[:, :AX_DIM]), xm[:, AX_DIM:]], 1)

    def decode(self, z):
        adj = torch.sigmoid(self._mlp("de_adj_fc", z[:, :A_DIM + AX_DIM]))
        x = torch.sigmoid(self._mlp("de_x_fc", z[:, A_DIM:])) - 0.5
        return adj, x


class CModel(nn.Module):
    """Their stiffness predictor C(z) (9 orthotropic components, rho = 0.15, E_s = 1)."""

    def __init__(self):
        super().__init__()
        h = [LATENT, 400, 800, 1000, 400, 400, 200]
        layers = [("e_fc1", nn.Linear(LATENT, h[0], bias=False)), ("e_relu1", nn.ReLU())]
        for i in range(1, len(h)):
            layers += [(f"e_fc{i + 1}", nn.Linear(h[i - 1], h[i], bias=False)), (f"e_relu{i + 1}", nn.ReLU()),
                       (f"e_dropout{i + 1}", nn.Dropout(0.0))]
        layers.append(("de_out", nn.Linear(h[-1], 9, bias=False)))
        self.model = nn.Sequential()
        for name, m in layers:
            self.model.add_module(name, m)

    def forward(self, z):
        return self.model(z)


def load(vae_path, c_path=None, device="cpu"):
    vae = VAE()
    vae.load_state_dict(torch.load(vae_path, map_location=device, weights_only=True))
    vae.eval().to(device)
    cm = None
    if c_path:
        cm = CModel()
        cm.load_state_dict(torch.load(c_path, map_location=device, weights_only=True))
        cm.eval().to(device)
    return vae, cm


def _bary2(s, t):
    N = [(1 - s) * (1 - t) / 4, (1 - s) * (1 + t) / 4, (1 + s) * (1 + t) / 4, (1 + s) * (1 - t) / 4]
    m = [1, 1, 0, 0]
    n = [1, 0, 0, 1]
    return sum(a * b for a, b in zip(N, m)), sum(a * b for a, b in zip(N, n))


def _bary3(s, t, q):
    corners = [(1, 1, 1), (1, 1, 0), (1, 0, 1), (1, 0, 0), (0, 1, 1), (0, 1, 0), (0, 0, 1), (0, 0, 0)]
    signs = [(-1, -1, -1), (-1, -1, 1), (-1, 1, -1), (-1, 1, 1), (1, -1, -1), (1, -1, 1), (1, 1, -1), (1, 1, 1)]
    out = np.zeros(3)
    for c, sg in zip(corners, signs):
        N = (1 + sg[0] * s) * (1 + sg[1] * t) * (1 + sg[2] * q) / 8
        out += N * np.array(c)
    return out


def ptb2nodes(ptb):
    """Node offsets (27, 3) -> octant node positions (27, 3); same mapping as their models/utils.py."""
    p = NODES_INIT.copy()
    for n in X_EDGE:
        p[n, 0] = ptb[n, 0] + 0.5
    for n in Y_EDGE:
        p[n, 1] = ptb[n, 1] + 0.5
    for n in Z_EDGE:
        p[n, 2] = ptb[n, 2] + 0.5
    for n in XY_FACE:
        p[n, 0], p[n, 1] = _bary2(ptb[n, 0], ptb[n, 1])
    for n in YZ_FACE:
        p[n, 1], p[n, 2] = _bary2(ptb[n, 1], ptb[n, 2])
    for n in XZ_FACE:
        p[n, 0], p[n, 2] = _bary2(ptb[n, 0], ptb[n, 2])
    for n in BODY:
        p[n] = _bary3(*ptb[n])
    return p


def to_octant(adj_prob, x_out):
    """Decoder outputs (numpy, one structure) -> (27x27 0/1 adjacency, 27x3 node positions)."""
    up = np.zeros((NN, NN))
    up[A_ROW, A_COL] = adj_prob > 0.5
    adj = ((up + up.T) > 0).astype(float)
    np.fill_diagonal(adj, 0)
    xv = np.clip(x_out, -0.5, 0.5)
    xv[np.abs(xv) < 1e-3] = 0.0
    ptb = np.zeros((NN, 3))
    ptb[X_ROW, X_COL] = xv
    return adj, ptb2nodes(ptb)


def from_octant(adj, ptb):
    """(27x27 adjacency, 27x3 offsets) -> encoder inputs (378,), (27,)."""
    a = ((adj + adj.T) > 0).astype(np.float32)
    return a[A_ROW, A_COL], ptb[X_ROW, X_COL].astype(np.float32)


def nodes2ptb(p):
    """Inverse of ptb2nodes: octant positions (27, 3) in this ordering -> offsets (27, 3)."""
    ptb = np.zeros((NN, 3))
    for n in X_EDGE:
        ptb[n, 0] = p[n, 0] - 0.5
    for n in Y_EDGE:
        ptb[n, 1] = p[n, 1] - 0.5
    for n in Z_EDGE:
        ptb[n, 2] = p[n, 2] - 0.5
    for n in XY_FACE:
        ptb[n, 0], ptb[n, 1] = 1 - 2 * p[n, 0], 1 - 2 * p[n, 1]
    for n in YZ_FACE:
        ptb[n, 1], ptb[n, 2] = 1 - 2 * p[n, 1], 1 - 2 * p[n, 2]
    for n in XZ_FACE:
        ptb[n, 0], ptb[n, 2] = 1 - 2 * p[n, 0], 1 - 2 * p[n, 2]
    for n in BODY:
        ptb[n] = 1 - 2 * p[n]
    return ptb


def from_csv_ordering(adj, pos):
    """A structure in dataGeneration/nodesInit.csv ordering (our generator) -> this ordering:
    same node indices, x and y coordinates exchanged (a mirror image, so C11<->C22, C13<->C23, C44<->C55)."""
    return adj, pos[:, [1, 0, 2]]
