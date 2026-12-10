"""Multi-fidelity correction: learn voxel-FE (3D solid) properties from strut-model labels.

Inputs: one or more voxel_check.npz files (rows: structure x density with k_net, C_beam, k_vox, C_vox, rho, r).
Model: ridge regression with quadratic features on [log kappa_ii, log E_i, log G_i (strut models), log rho, log r]
-> log(voxel / strut) for kappa_ii, E_i, G_i (9 outputs). Pure numpy, 5-fold cross-validation grouped by structure.
Reports, per property, the error of (a) the raw strut value, (b) strut x per-density median ratio, (c) the model.

Example: python scripts/fit_fidelity.py --runs runs/voxel_eth1000.npz runs/voxel_gen1000.npz --out runs/fidelity.npz
"""
import argparse

import numpy as np


def props(k, C):
    E = 1.0 / np.einsum("nii->ni", np.linalg.inv(C))[:, :3]
    return np.concatenate([np.einsum("nii->ni", k), E, np.einsum("nii->ni", C)[:, 3:]], 1)


def features(Ps, rho, r):
    x = np.concatenate([np.log(Ps), np.log(rho)[:, None], np.log(r)[:, None]], 1)
    iu = np.triu_indices(x.shape[1])
    quad = (x[:, :, None] * x[:, None, :])[:, iu[0], iu[1]]
    return np.concatenate([np.ones((len(x), 1)), x, quad], 1)


def ridge(X, Y, lam):
    mu, sd = X[:, 1:].mean(0), X[:, 1:].std(0) + 1e-12
    Z = np.concatenate([X[:, :1], (X[:, 1:] - mu) / sd], 1)
    A = Z.T @ Z + lam * np.diag(np.r_[0, np.ones(Z.shape[1] - 1)])
    W = np.linalg.solve(A, Z.T @ Y)
    return lambda Xn: np.concatenate([Xn[:, :1], (Xn[:, 1:] - mu) / sd], 1) @ W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--lam", type=float, default=1.0)
    a = ap.parse_args()
    P_s, P_v, rho, r, grp = [], [], [], [], []
    for gi, f in enumerate(a.runs):
        R = np.load(f)
        P_s.append(props(R["k_net"], R["C_beam"]))
        P_v.append(props(R["k_vox"], R["C_vox"]))
        rho.append(R["rho"])
        r.append(R["r"])
        grp.append(gi * 10 ** 8 + R["idx"])
    P_s, P_v, rho, r, grp = map(np.concatenate, (P_s, P_v, rho, r, grp))
    Y = np.log(P_v / P_s)
    X = features(P_s, rho, r)
    ug = np.unique(grp)
    perm = np.random.default_rng(0).permutation(len(ug))
    fold = {g: int(perm[i] % 5) for i, g in enumerate(ug)}
    fk = np.array([fold[g] for g in grp])
    pred_model, pred_off = np.zeros_like(Y), np.zeros_like(Y)
    for k in range(5):
        tr, te = fk != k, fk == k
        pred_model[te] = ridge(X[tr], Y[tr], a.lam)(X[te])
        for rv in np.unique(rho):
            m_tr, m_te = tr & (rho == rv), te & (rho == rv)
            pred_off[m_te] = np.median(Y[m_tr], 0)
    names = ["kappa_11", "kappa_22", "kappa_33", "E_1", "E_2", "E_3", "G_23", "G_31", "G_12"]
    print(f"{len(Y)} rows ({len(ug)} structures, densities {np.unique(rho)}); 5-fold CV grouped by structure")
    print(f"{'property':9s}  median |error| vs voxel:  strut   strut x density-ratio   model      | R2(log voxel): strut  model")
    for j, n in enumerate(names):
        e0 = np.median(np.abs(np.expm1(-Y[:, j])))
        e1 = np.median(np.abs(np.expm1(pred_off[:, j] - Y[:, j])))
        e2 = np.median(np.abs(np.expm1(pred_model[:, j] - Y[:, j])))
        lv = np.log(P_v[:, j])
        r2 = lambda p: 1 - ((p - lv) ** 2).sum() / ((lv - lv.mean()) ** 2).sum()  # noqa: E731
        print(f"{n:9s}  {e0:24.3f} {e1:15.3f} {e2:11.3f}      | {r2(np.log(P_s[:, j])):14.4f} {r2(np.log(P_s[:, j]) + pred_model[:, j]):7.4f}")
    if a.out:
        np.savez(a.out, W_features="quadratic in [log strut props, log rho, log r]", names=np.array(names),
                 pred_model=pred_model, Y=Y, rho=rho)


if __name__ == "__main__":
    main()
