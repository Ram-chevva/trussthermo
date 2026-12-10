"""Q3: steering the pretrained truss VAE (Zheng et al. 2023) toward stiffness-conductivity decoupling.

Exact evaluation of a latent z: decode -> octant (adjacency, positions) -> periodic truss ->
    resistor-network conductivity and Timoshenko-frame stiffness at relative density RHO.
Objectives (log scale, larger is better; E = directional Young's modulus / E_s, G = C44..C66 / E_s, kappa / k_s).
The network bound eps:C:eps / E_s <= tr(eps kappa eps^T) / k_s caps E_i <= kappa_ii (attained by straight columns), so
"stiff but insulating along the same axis" is trivial; the objectives target modes where the data stay far from the bound:
    shear_efficiency : log(G_23 / ((kappa_22 + kappa_33) / 4))      shear stiffness per unit conduction (bound: <= 0)
    cross_decoupled  : log(E_3 / kappa_33) - log(E_1 / kappa_11)    stiff-per-conduction contrast between z and x
Invalid designs get reward None: empty, disconnected on the torus, not 3D-spanning when tiled (the winding
lattice of the cycles has rank < 3: rods or sheets, kappa and E vanish along some axis), or non-positive-definite C.
The spanning check closes a loophole of v2: sheet- or rod-like designs have E_i, kappa_ii ~ 0 along some axis,
so ratios of them are arbitrary (scripts/audit_validity.py re-checks the v2 designs). Interpenetrating designs (several unconnected 3D-spanning copies) are allowed but flagged ("pieces").

Steering methods (each limited to the same number of exact evaluations):
    random    : decode perturbed encodings of random training structures, keep the best
    cmaes     : CMA-ES on z (own compact implementation), exact reward
    policy    : reward-weighted Gaussian latent policy (RL-style, gradient-free policy improvement),
                with the reward from the exact solvers ("exact") or from the latent surrogate ("surrogate")
    ppo       : proximal policy optimization (clipped objective) of a diagonal-Gaussian latent policy, one-step
                episodes whose action is a whole latent vector (the formulation of Chen et al., EAAI 2026),
                with exact or surrogate reward
    gradient  : Adam on z through the latent surrogate, with a Mahalanobis penalty that keeps z near the data;
                candidates along the trajectories are verified with the exact solvers
"""
import warnings
from collections import Counter

import numpy as np
import torch
import torch.nn as nn

from . import zheng_vae as zv
from .bounds import kappa_strain_matrix, tensor_bound_ratio  # noqa: F401  (re-exported)
from .geometry import is_connected, zheng_to_periodic
from .lattices import standard_lattices  # noqa: F401  (re-exported)
from .stiffness import radius_for_density, stiffness
from .thermal import conductivity
from .topology import lift_topology

# Everything here runs on CPU. PyTorch probes for CUDA once per process (autograd does it on the first backward pass);
# on nodes whose NVIDIA driver is older than PyTorch's CUDA runtime that probe warns "driver too old". Probing once
# here, quietly, caches the answer (no GPU), so the probe never runs, or warns, again.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    torch.cuda.device_count()

RHO = 0.15
DEFAULT_OBJECTIVES = ("shear_efficiency", "cross_decoupled")
OBJECTIVES = DEFAULT_OBJECTIVES + ("cross_kfloor",)
# cross_kfloor: cross decoupling with a conductivity floor along x, so x must carry heat (half of a cubic lattice's
# kappa = rho/3 at rho = 0.15); each unit of log-shortfall below the floor costs KFLOOR_W.
KFLOOR = 0.025
KFLOOR_W = 50.0


# ------------------------------------------------------------------ exact evaluation
def exact_props(octant):
    """octant = (adj, pos) -> truss_props(...) of the periodic truss, or a string naming why it is invalid."""
    A, P = octant
    if A.sum() == 0:
        return "empty"
    key = np.packbits(((A + A.T) > 0)[np.triu_indices(zv.NN, 1)]).tobytes()
    return truss_props(zheng_to_periodic(A, P), key, reason=True)


def check_valid(t):
    """(None, pieces) if the tiled truss spans all three axes, else (reason, 0); pieces > 1 = interpenetrating copies."""
    if len(t.edges) == 0:
        return "empty", 0
    if not is_connected(t):
        return "disconnected", 0
    rank, pieces = lift_topology(t)
    if rank < 3:
        return "not_3d_spanning", 0
    return None, pieces


def truss_props(t, key=b"", reason=False):
    """Exact properties of a periodic truss at RHO: dict(E (3,), G (3,), kappa (3,), trk, Ciijj, bound, pieces, key).
    Invalid trusses give None (reason=False) or a string naming the reason (reason=True).
    bound = max over strains of eps:C:eps / tr(eps kappa eps^T) (<= 1 for pin-jointed networks)."""
    bad, pieces = check_valid(t)
    if bad is None:
        r = radius_for_density(t, RHO)
        C = stiffness(t, r)
        if not np.isfinite(C).all() or np.linalg.eigvalsh(C).min() <= 1e-9 * np.abs(C).max():
            bad = "C_not_pd"
        else:
            k = conductivity(t, np.full(len(t.edges), np.pi * r * r))
            if np.linalg.eigvalsh(k).min() <= 1e-6 * RHO:          # implied by rank 3; numerical guard
                bad = "kappa_singular"
    if bad is not None:
        return bad if reason else None
    E = 1.0 / np.diag(np.linalg.inv(C))[:3]
    return dict(E=E, G=np.diag(C)[3:].copy(), kappa=np.diag(k).copy(), trk=float(np.trace(k)),
                Ciijj=float(C[:3, :3].sum()), bound=tensor_bound_ratio(C, k), pieces=int(pieces), key=key)


# target-matching objectives: name -> (log E_3/E_s, log kappa_33/k_s) to hit at RHO; set by scripts/steer.py
TARGETS = {}


def objective(name, E, kappa, G):
    E, kappa, G = np.asarray(E), np.asarray(kappa), np.asarray(G)
    if name in TARGETS:
        lE, lk = TARGETS[name]
        return -((np.log(E[..., 2]) - lE) ** 2 + (np.log(kappa[..., 2]) - lk) ** 2)
    if name == "shear_efficiency":
        return np.log(G[..., 0] / ((kappa[..., 1] + kappa[..., 2]) / 4))
    if name in ("cross_decoupled", "cross_kfloor"):
        cross = np.log(E[..., 2] / kappa[..., 2]) - np.log(E[..., 0] / kappa[..., 0])
        if name == "cross_kfloor":
            cross = cross - KFLOOR_W * np.maximum(0.0, np.log(KFLOOR) - np.log(kappa[..., 0]))
        return cross
    raise ValueError(name)


class Evaluator:
    """Decodes latents and evaluates them exactly (in parallel); counts exact evaluations."""

    def __init__(self, vae, pool=None):
        self.vae, self.pool, self.n_exact = vae, pool, 0
        self.invalid = Counter()          # reason -> count over all exact evaluations

    def octants(self, z):
        with torch.no_grad():
            adj, x = self.vae.decode(torch.as_tensor(np.asarray(z), dtype=torch.float32))
        return [zv.to_octant(a, b) for a, b in zip(adj.numpy(), x.numpy())]

    def __call__(self, z, obj):
        octs = self.octants(z)
        self.n_exact += len(octs)
        props = self.pool.map(exact_props, octs, chunksize=1) if self.pool else [exact_props(o) for o in octs]
        self.invalid.update(p for p in props if isinstance(p, str))
        props = [None if isinstance(p, str) else p for p in props]
        rew = [None if p is None else float(objective(obj, p["E"], p["kappa"], p["G"])) for p in props]
        return rew, props


# ------------------------------------------------------------------ latent surrogate
class LatentSurrogate(nn.Module):
    """z (48) -> [log E_1..3/rho, log kappa_11..33/rho, log G_23,31,12/rho] at RHO; trained on encoded ETH structures."""

    def __init__(self, hidden=512, depth=4):
        super().__init__()
        layers, d = [], zv.LATENT
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers.append(nn.Linear(d, 9))
        self.net = nn.Sequential(*layers)
        self.register_buffer("z_mu", torch.zeros(zv.LATENT))
        self.register_buffer("z_sd", torch.ones(zv.LATENT))
        self.register_buffer("y_mu", torch.zeros(9))
        self.register_buffer("y_sd", torch.ones(9))

    def forward(self, z):
        return self.net((z - self.z_mu) / self.z_sd) * self.y_sd + self.y_mu

    def objective(self, z, name):
        y = self(z)
        logE, logk, logG = y[:, :3], y[:, 3:6], y[:, 6:]
        if name in TARGETS:                  # surrogate predicts log(property / rho)
            lE, lk = TARGETS[name]
            lr = float(np.log(RHO))
            return -((logE[:, 2] + lr - lE) ** 2 + (logk[:, 2] + lr - lk) ** 2)
        if name == "shear_efficiency":
            return logG[:, 0] - torch.log((torch.exp(logk[:, 1]) + torch.exp(logk[:, 2])) / 4)
        cross = (logE[:, 2] - logk[:, 2]) - (logE[:, 0] - logk[:, 0])
        if name == "cross_decoupled":
            return cross
        if name == "cross_kfloor":                # surrogate predicts log(kappa / rho)
            short = float(np.log(KFLOOR / RHO)) - logk[:, 0]
            return cross - KFLOOR_W * torch.clamp(short, min=0.0)
        raise ValueError(name)


# ------------------------------------------------------------------ helpers
class Tracker:
    """Keeps every exactly evaluated design; reports best-so-far versus exact-evaluation count."""

    def __init__(self):
        self.z, self.rew, self.props, self.curve = [], [], [], []

    def add(self, z, rew, props, n_exact):
        for zi, r, p in zip(z, rew, props):
            self.z.append(np.asarray(zi))
            self.rew.append(-np.inf if r is None else r)
            self.props.append(p)
        self.curve.append((n_exact, max(self.rew)))

    def top(self, k=20, unique=True):
        order = np.argsort(self.rew)[::-1]
        out, seen = [], set()
        for i in order:
            if not np.isfinite(self.rew[i]):
                break
            key = self.props[i]["key"]
            if unique and key in seen:
                continue
            seen.add(key)
            out.append(i)
            if len(out) == k:
                break
        return out


def _fill(rew):
    """Invalid designs get the worst valid reward minus 1 (for rank-based updates)."""
    r = np.array([np.nan if x is None else x for x in rew], float)
    lo = np.nanmin(r) if np.isfinite(r).any() else 0.0
    return np.where(np.isnan(r), lo - 1.0, r)


# ------------------------------------------------------------------ methods
def run_random(ev, obj, Z_data, sd, budget, batch, rng, scale=0.5):
    tr = Tracker()
    while ev.n_exact < budget:
        b = min(batch, budget - ev.n_exact)
        z = Z_data[rng.integers(len(Z_data), size=b)] + scale * sd * rng.standard_normal((b, len(sd)))
        rew, props = ev(z, obj)
        tr.add(z, rew, props, ev.n_exact)
    return tr


def run_cmaes(ev, obj, Z_data, sd, budget, batch, rng, sigma0=0.5):
    """Compact (mu/mu_w, lambda)-CMA-ES in coordinates whitened by the data std."""
    n = Z_data.shape[1]
    lam = batch
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1 / (w ** 2).sum()
    cc, cs = (4 + mueff / n) / (n + 4 + 2 * mueff / n), (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chiN = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    m = (Z_data[rng.integers(len(Z_data))] / sd).copy()
    sigma, C = sigma0, np.eye(n)
    pc, ps = np.zeros(n), np.zeros(n)
    tr = Tracker()
    while ev.n_exact < budget:
        lam_k = min(lam, budget - ev.n_exact)
        D2, B = np.linalg.eigh(C)
        D = np.sqrt(np.maximum(D2, 1e-20))
        y = rng.standard_normal((lam_k, n)) * D @ B.T
        x = m + sigma * y
        rew, props = ev(x * sd, obj)
        tr.add(x * sd, rew, props, ev.n_exact)
        if lam_k < lam:
            break
        f = _fill(rew)
        idx = np.argsort(-f)[:mu]
        y_w = w @ y[idx]
        m = m + sigma * y_w
        invsqrtC = B @ np.diag(1 / D) @ B.T
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * invsqrtC @ y_w
        hsig = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * ev.n_exact / lam)) / chiN < 1.4 + 2 / (n + 1)
        pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * y_w
        C = ((1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C)
             + cmu * (y[idx].T * w) @ y[idx])
        sigma *= np.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1))
    return tr


def run_policy(ev, obj, Z_data, sd, budget, batch, rng, reward="exact", surrogate=None, beta=5.0, lr=0.5):
    """Reward-weighted latent policy: Gaussian N(m, diag(s^2)); samples weighted by softmax(beta * z-scored reward).
    reward="surrogate": the update uses the latent surrogate; every sample is still evaluated exactly (for the record)."""
    m, s = Z_data.mean(0).copy(), Z_data.std(0).copy()
    tr = Tracker()
    while ev.n_exact < budget:
        b = min(batch, budget - ev.n_exact)
        z = m + s * rng.standard_normal((b, len(m)))
        rew, props = ev(z, obj)
        tr.add(z, rew, props, ev.n_exact)
        if reward == "exact":
            f = _fill(rew)
        else:
            with torch.no_grad():
                f = surrogate.objective(torch.as_tensor(z, dtype=torch.float32), obj).numpy()
        a = beta * (f - f.mean()) / (f.std() + 1e-12)
        wts = np.exp(a - a.max())
        wts /= wts.sum()
        m_new = wts @ z
        s_new = np.sqrt(wts @ (z - m_new) ** 2) + 1e-6
        m = (1 - lr) * m + lr * m_new
        s = (1 - lr) * s + lr * s_new
    return tr


def _gauss_logp(x, u, v):
    """log density (up to a constant) of x under N(u, diag(exp(v))^2), summed over the latent dimensions."""
    return (-0.5 * ((x - u) * torch.exp(-v)) ** 2 - v).sum(1)


def run_ppo(ev, obj, Z_data, sd, budget, batch, rng, reward="exact", surrogate=None, epochs=10, clip=0.2, lr=0.05):
    """PPO on a diagonal-Gaussian latent policy, one-step episodes (action = a whole latent vector).
    z = m0 + s0 * x with x ~ N(u, diag(exp(v))^2); u = v = 0 at the start, i.e. the spread of the data.
    Each batch: advantage = batch-standardized reward; `epochs` Adam steps on the clipped surrogate objective.
    reward="surrogate": the update uses the latent surrogate; every sample is still evaluated exactly (for the record)."""
    m0 = torch.as_tensor(Z_data.mean(0), dtype=torch.float32)
    s0 = torch.as_tensor(Z_data.std(0), dtype=torch.float32)
    u = torch.zeros(len(m0), requires_grad=True)
    v = torch.zeros(len(m0), requires_grad=True)
    opt = torch.optim.Adam([u, v], lr=lr)
    tr = Tracker()
    while ev.n_exact < budget:
        b = min(batch, budget - ev.n_exact)
        with torch.no_grad():
            x = u + torch.exp(v) * torch.as_tensor(rng.standard_normal((b, len(m0))), dtype=torch.float32)
            logp_old = _gauss_logp(x, u, v)
            z = (m0 + s0 * x).numpy()
        rew, props = ev(z, obj)
        tr.add(z, rew, props, ev.n_exact)
        if reward == "exact":
            f = _fill(rew)
        else:
            with torch.no_grad():
                f = surrogate.objective(torch.as_tensor(z, dtype=torch.float32), obj).numpy()
        adv = torch.as_tensor((f - f.mean()) / (f.std() + 1e-12), dtype=torch.float32)
        for _ in range(epochs):
            opt.zero_grad()
            ratio = torch.exp(_gauss_logp(x, u, v) - logp_old)
            loss = -torch.min(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + clip) * adv).mean()
            loss.backward()
            opt.step()
    return tr


def run_gradient(ev, obj, Z_data, sd, budget, batch, rng, surrogate, steps=200, lr=0.02, lam=0.05, n_verify=10):
    """Adam on z through the surrogate from random encodings; exact checks at n_verify points per trajectory."""
    Linv = torch.as_tensor(1.0 / sd, dtype=torch.float32)
    center = torch.as_tensor(Z_data.mean(0), dtype=torch.float32)
    tr = Tracker()
    checkpoints = set(np.linspace(steps // n_verify, steps, n_verify).astype(int))
    while ev.n_exact < budget:
        b = max(1, min(batch // n_verify, (budget - ev.n_exact) // n_verify))
        z = torch.as_tensor(Z_data[rng.integers(len(Z_data), size=b)], dtype=torch.float32).requires_grad_(True)
        opt = torch.optim.Adam([z], lr=lr)
        for k in range(1, steps + 1):
            opt.zero_grad()
            maha = (((z - center) * Linv) ** 2).sum(1)
            loss = (-surrogate.objective(z, obj) + lam * torch.relu(maha - zv.LATENT)).sum()
            loss.backward()
            opt.step()
            if k in checkpoints and ev.n_exact < budget:
                zz = z.detach().numpy().copy()[: budget - ev.n_exact]
                rew, props = ev(zz, obj)
                tr.add(zz, rew, props, ev.n_exact)
    return tr
