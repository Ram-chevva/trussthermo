"""Classic reference lattices as periodic trusses (cell [-1,1]^3, period 2)."""
import numpy as np

from .geometry import PeriodicTruss


def standard_lattices():
    """Classic cubic lattices in the period-2 cell: simple cubic, BCC, octet (FCC), diamond."""
    per = np.array([2.0, 2.0, 2.0])
    out = {}
    out["SC"] = PeriodicTruss(np.zeros((1, 3)), np.zeros((3, 2), int), np.eye(3) * 2.0, per)
    out["BCC"] = PeriodicTruss(np.array([[0, 0, 0], [1, 1, 1.]]), np.array([[1, 0]] * 8),
                               np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float), per)
    fcc = np.array([[0, 0, 0], [1, 1, 0], [1, 0, 1], [0, 1, 1.]])
    nb = np.array([v for v in np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1])).T.reshape(-1, 3)
                   if (np.abs(v) == 1).sum() == 2], float)                       # 12 nearest-neighbour vectors
    e, d = [], []
    for i, p in enumerate(fcc):
        for v in nb:
            q = p + v
            j = int(np.argmin(np.abs(((fcc - q + 1) % 2) - 1).sum(1)))
            if (i, j, tuple(v)) not in {(jj, ii, tuple(-vv)) for ii, jj, vv in zip(*[[x[0] for x in e], [x[1] for x in e], d])}:
                e.append((i, j))
                d.append(v)
    out["octet"] = PeriodicTruss(fcc, np.array(e), np.array(d), per)
    B = fcc + 0.5
    tet = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) * 0.5
    e, d = [], []
    for i, p in enumerate(fcc):
        for v in tet:
            q = p + v
            j = int(np.argmin(np.abs(((B - q + 1) % 2) - 1).sum(1)))
            e.append((i, 4 + j))
            d.append(v)
    out["diamond"] = PeriodicTruss(np.vstack([fcc, B]), np.array(e), np.array(d), per)
    return out
