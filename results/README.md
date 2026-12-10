# Small result files

Enough to redraw every figure with `python scripts/make_figures.py` (no cluster, no large data).

- `figdata/` (from `scripts/figure_data.py`)
  - `q1_sample.npz`: 60k random structures per dataset and density: directional E/E_s, kappa/k_s, shear G/E_s,
    tensor-bound ratio, trace ratio.
  - `q3_targets.npz`: target-matching runs: best design per method and seed, and a sample of all designs.
  - `summary/steer_v3*_<objective>.json`: per-seed steering results and best-so-far curves (10 seeds x 10k evaluations).
  - `voxel/`: strut-model vs solid voxel-FE results (random structures of both datasets, finer-grid reruns of the
    bound violators, top-20 steered designs, top-20 ETH structures, standard lattices).
  - `designs/`: decoded top-20 designs (adjacency, positions) for shear and cross, ours and ETH's.
  - `fidelity.npz`: data of the strut-to-solid correction fit (`scripts/fit_fidelity.py`).
- `extremes.npz` (from `scripts/export_extremes.py`): 10 best and 10 worst designs per objective.

- `logs/`: output of the cluster jobs (Q1-Q3), copied from the run directory.
