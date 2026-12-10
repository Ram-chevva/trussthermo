"""Turn extremes.npz (scripts/export_extremes.py) into compact JSON for a 3D viewer: strut segments of one periodic
cell ([-1, 1]^3, period 2), strut radius at rho = 0.15, and the strut-model properties.

Example: python scripts/viewer_data.py extremes.npz viewer.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from trussthermo.geometry import zheng_to_periodic  # noqa: E402
from trussthermo.stiffness import radius_for_density  # noqa: E402


def segments(A, P):
    t = zheng_to_periodic(A, P)
    return draw_segments(t)


def draw_segments(t):
    p0 = t.pos[t.edges[:, 0]]
    p1 = p0 + t.d                               # d: edge vector to the neighbouring node's image
    shift = -t.period * np.floor(((p0 + p1) / 2 + t.period / 2) / t.period)   # strut midpoints into the cell
    base = np.hstack([p0 + shift, p1 + shift])
    # a strut on a cell face is shared with the opposite face: draw every periodic copy that lies in the closed cell
    h = t.period / 2
    keep = []
    for s in np.array(np.meshgrid(*[[-1, 0, 1]] * 3)).T.reshape(-1, 3) * t.period:
        c = base + np.tile(s, 2)
        inside = (np.abs(c[:, :3]) <= h + 1e-6).all(1) & (np.abs(c[:, 3:]) <= h + 1e-6).all(1)
        keep.append(c[inside])
    seg = np.round(np.vstack(keep), 3) + 0.0
    seg = np.unique([r if tuple(r[:3]) <= tuple(r[3:]) else np.r_[r[3:], r[:3]] for r in seg], axis=0)  # one per strut
    return seg.tolist(), float(radius_for_density(t, 0.15)), len(t.edges), len(t.pos)


def compact(seg):
    """segments -> (unique nodes rounded to 0.01, edge index pairs)."""
    s = np.round(np.asarray(seg), 2).reshape(-1, 3)
    nodes, inv = np.unique(s, axis=0, return_inverse=True)
    return np.rint(nodes * 100).astype(int).ravel().tolist(), inv.ravel().tolist()   # flat: x100 coords, index pairs


def main(src, dst, k=5):
    D = np.load(src)
    out = []
    for obj in ("shear_efficiency", "cross_decoupled"):
        for end in ("top", "bottom"):
            key = f"{obj}|{end}"
            for i, (A, P) in enumerate(zip(D[key + "|adj"][:k], D[key + "|pos"][:k])):
                seg, r, n_e, n_n = segments(A, P)
                nodes, edges = compact(seg)
                E, K, G = D[key + "|E"][i], D[key + "|kappa"][i], D[key + "|G"][i]
                out.append(dict(obj=obj, end=end, rank=i + 1, method=str(D[key + "|method"][i]),
                                seed=int(D[key + "|seed"][i]), reward=round(float(D[key + "|reward"][i]), 4),
                                E=np.round(E, 5).tolist(), k=np.round(K, 5).tolist(),
                                G=np.round(G, 5).tolist(), bound=round(float(D[key + "|bound"][i]), 4),
                                r=round(r, 4), struts=n_e, nodes=n_n, v=nodes, e=edges))
    with open(dst, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"{len(out)} designs -> {dst} ({os.path.getsize(dst) / 1e3:.0f} kB)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 5)
