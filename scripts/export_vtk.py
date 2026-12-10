"""Write truss unit cells as legacy-VTK polydata (.vtk) for ParaView: struts as lines, strut radius as cell data.

In ParaView: File > Open the .vtk files > Apply > Filters > Tube > set Radius to the value in the file name (or
Vary Radius: By Scalar, scalars "radius", Radius Factor 1, Radius 1) > Apply.

Sources (any combination):
    --extremes extremes.npz                 best/worst steered designs (scripts/export_extremes.py)
    --designs designs_*.npz                 design files (export_designs.py, export_eth_best.py)
    --eth-data DIR --eth-index I [I ...]    structures of a Zheng-format dataset (adjacency-matrix.npz, node-position.npz)
Example:
    python scripts/export_vtk.py --extremes extremes.npz --designs designs_eth_cross.npz --out vtk/ --tile 2
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from trussthermo.geometry import zheng_to_periodic  # noqa: E402
from trussthermo.stiffness import radius_for_density  # noqa: E402

NN = 27


def cell_segments(t):
    """Struts of one closed cell [-1, 1]^3: each strut midpoint wrapped into the cell, plus the periodic copies of
    struts lying on faces and edges, one segment per strut."""
    p0 = t.pos[t.edges[:, 0]]
    p1 = p0 + t.d
    base = np.hstack([p0, p1]) - np.tile(t.period * np.floor(((p0 + p1) / 2 + t.period / 2) / t.period), 2)
    h = t.period / 2
    keep = []
    for s in np.array(np.meshgrid(*[[-1, 0, 1]] * 3)).T.reshape(-1, 3) * t.period:
        c = base + np.tile(s, 2)
        keep.append(c[(np.abs(c[:, :3]) <= h + 1e-6).all(1) & (np.abs(c[:, 3:]) <= h + 1e-6).all(1)])
    seg = np.round(np.vstack(keep), 6) + 0.0
    return np.unique([r if tuple(r[:3]) <= tuple(r[3:]) else np.r_[r[3:], r[:3]] for r in seg], axis=0)


def write_vtk(path, seg, radius, title, tile=1):
    shifts = np.array(np.meshgrid(*[np.arange(tile) * 2.0] * 3)).T.reshape(-1, 3)
    seg = np.vstack([seg + np.tile(s, 2) for s in shifts])
    pts, inv = np.unique(np.round(seg.reshape(-1, 3), 6), axis=0, return_inverse=True)
    lines = inv.reshape(-1, 2)
    with open(path, "w") as f:
        f.write(f"# vtk DataFile Version 3.0\n{title[:250]}\nASCII\nDATASET POLYDATA\n")
        f.write(f"POINTS {len(pts)} float\n")
        f.write("\n".join(f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in pts) + "\n")
        f.write(f"LINES {len(lines)} {3 * len(lines)}\n")
        f.write("\n".join(f"2 {a} {b}" for a, b in lines) + "\n")
        f.write(f"CELL_DATA {len(lines)}\nSCALARS radius float 1\nLOOKUP_TABLE default\n")
        f.write("\n".join([f"{radius:.6f}"] * len(lines)) + "\n")


def export(out, name, A, P, rho, tile, note=""):
    t = zheng_to_periodic(A, P)
    r = float(radius_for_density(t, rho))
    fn = os.path.join(out, f"{name}_r{r:.4f}.vtk")
    write_vtk(fn, cell_segments(t), r, f"{name} rho={rho} strut radius={r:.4f} (cell [-1,1]^3) {note}", tile)
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extremes", default=None)
    ap.add_argument("--designs", nargs="*", default=[])
    ap.add_argument("--eth-data", default=None)
    ap.add_argument("--eth-index", type=int, nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--rho", type=float, default=0.15)
    ap.add_argument("--tile", type=int, default=1, help="cells per axis (1: one unit cell, 2: 2x2x2 block)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = []
    if a.extremes:
        D = np.load(a.extremes)
        for obj, tag in (("shear_efficiency", "shear"), ("cross_decoupled", "cross")):
            for end in ("top", "bottom"):
                key = f"{obj}|{end}"
                for i, (A, P) in enumerate(zip(D[key + "|adj"], D[key + "|pos"])):
                    note = f"reward={float(D[key + '|reward'][i]):.4f} method={D[key + '|method'][i]}"
                    files.append(export(a.out, f"{tag}_{'best' if end == 'top' else 'worst'}{i + 1:02d}", A, P, a.rho, a.tile, note))
    for path in a.designs:
        D = np.load(path)
        stem = os.path.splitext(os.path.basename(path))[0].replace("designs_", "")
        for i, (A, P) in enumerate(zip(D["adj"], D["pos"])):
            files.append(export(a.out, f"{stem}{i + 1:02d}", A, P, a.rho, a.tile, f"method={D['method'][i]}"))
    if a.eth_index:
        from scipy import sparse
        adj = sparse.load_npz(os.path.join(a.eth_data, "adjacency-matrix.npz")).tocsr()
        pos = sparse.load_npz(os.path.join(a.eth_data, "node-position.npz")).tocsr()
        for i in a.eth_index:
            A, P = adj[i * NN:(i + 1) * NN].toarray(), pos[i * NN:(i + 1) * NN].toarray()
            files.append(export(a.out, f"eth{i}", A, P, a.rho, a.tile))
    print(f"{len(files)} files -> {a.out}  (first: {os.path.basename(files[0]) if files else '-'})")


if __name__ == "__main__":
    main()
