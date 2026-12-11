# trussthermo

Thermal conductivity and stiffness of 3D truss metamaterials: a cross-property bound, graph-network surrogates,
and steering a pretrained truss generator toward the bound. CSCE 883 (Machine Learning, Fall 2026) course project,
University of South Carolina.

In a truss lattice, heat and load travel along the same struts, so stiffness and conduction are linked. This repo
asks how far apart the two can be pushed, direction by direction, in three steps:

| | Question | Result |
|---|---|---|
| **Q1** | Is there a limit? | In every direction, E/E<sub>s</sub> ≤ κ/k<sub>s</sub> (relative stiffness ≤ relative conductivity). Proved for struts that carry load by stretching; with bending included (rigid joints), 0 violations in 3.97M labelled cases (~2M lattices; ours at three densities). In full 3D (voxel) models of 2,000 lattices the per-direction form held for all (max 0.98); the summed (trace) form exceeded 1 for 79 of them. |
| **Q2** | Can a model predict both? | A GNN on the strut graph reaches R² 0.9994 (κ) and 0.998 (stiffness, ρ = 0.15) on unseen topologies, 0.992 / 0.944 on the 10% most-decoupled topologies. MLPs on descriptors: 0.51 / 0.64. Training one model on both did not help. |
| **Q3** | Can we design to the limit? | Searching the latent space of the pretrained Zheng et al. VAE, scored with the exact solvers (10 seeds × 10,000 evaluations per method), reaches the shear bound (1.00 vs 0.90 for the best of the 965k ETH structures) and 48× cross decoupling with CMA-ES (ETH best 20.5×). In the full 3D (voxel) model, the top 20 keep a median of 0.83 (shear) and 20× (cross) vs 0.71 and 3.2× for the best ETH structures. Learned (surrogate) rewards are gamed: PPO reaches 38× with the exact reward and 19× with the surrogate. |

Numbers above are from the result files in `results/` and the run logs; `scripts/make_figures.py` prints the Q1 and
Q3 ones as it redraws the figures.

## Layout

```
trussthermo/          the package: solvers, bound, topology checks, generator port, VAE loader, models, steering
  geometry.py           octant graph (Zheng et al. encoding) -> periodic cell [-1,1]^3, strut area for a density
  thermal.py            resistor-network conductivity tensor (exact) and affine bound
  stiffness.py          rigid-jointed Timoshenko frame homogenization (6x6 stiffness)
  voxel.py              voxel finite elements of the full lattice shape (the 3D check)
  bounds.py             the stiffness-conductivity tensor bound
  topology.py           3D-spanning / interpenetration checks
  generate.py           port of the Zheng et al. dataset generator
  zheng_vae.py          loader/decoder for the pretrained Zheng et al. VAE
  models.py             MLP, GNN and angle-GNN surrogates (Q2)
  steer.py              latent-space steering methods and objectives (Q3)
  lattices.py           SC, BCC, octet, diamond reference lattices
  base_lattices/, nodesInit.csv   base lattices and node layout from Zheng et al.
scripts/              command-line steps (each has --help and a usage example in its docstring)
slurm/                the batch scripts used on the USC cluster (see "Cluster scripts")
tests/                solver checks against analytic cases
results/              small result files: figure data, steering summaries, voxel checks, best/worst designs
vae_weights/          pretrained Zheng et al. VAE (see SOURCE.txt)
```

## Install

Python ≥ 3.10.

```bash
pip install -r requirements.txt
```

torch is needed for Q2, the VAE and Q3; pyamg for the voxel FE; scikit-fem only for `scripts/indep_check.py`.
On the cluster we used two conda environments (torch, and pyamg/scikit-fem); one environment with everything also works.

Check the solvers (each prints its checks and `ALL PASSED`, warnings are errors):

```bash
for t in thermal stiffness topology voxel; do python -W error tests/test_$t.py; done
```

## Data

- **ETH dataset** (Zheng et al. 2023, 965,736 trusses, stiffness labels only): ETH Zurich Research Collection,
  [doi.org/10.3929/ethz-b-000618078](https://doi.org/10.3929/ethz-b-000618078). Put its files in `data/eth/raw/data/`.
- **Our labels and regenerated set** (κ and stiffness for the ETH set; 1M regenerated trusses with κ and stiffness at
  ρ = 0.05, 0.15, 0.30; steering runs): [Zenodo DOI — to be added]. Or regenerate them with the steps below.
- **VAE weights**: `vae_weights/`, from the Zheng et al. repository (MIT licence); `vae_weights/SOURCE.txt` and
  `trussthermo/zheng_vae.py` say which files and commit.

All properties are normalized by those of the bulk material: κ/k<sub>s</sub>, E/E<sub>s</sub>. Struts are solid circular cylinders
of one radius per structure, chosen so that the strut volume is a fraction ρ of the cell (node overlap ignored).

## Reproduce

Paths below assume `data/` and `runs/` next to the repo. Most steps use all cores of the machine (`--workers`).

**Datasets and labels (Q1)**

```bash
# regenerate 1M trusses with the authors' generator (port), then label them
python scripts/generate_dataset.py --out data/gen1M --n-total 1000000
python scripts/label_kappa.py --data data/gen1M --out data/gen1M/kappa.npz
for r in 0.05 0.15 0.30; do
  python scripts/label_stiffness.py --data data/gen1M --out data/gen1M/stiffness_rho$r.npz --rho $r
done
# the ETH set at rho = 0.15
python scripts/label_kappa.py --data data/eth/raw/data --out data/eth/kappa.npz
python scripts/label_stiffness.py --data data/eth/raw/data --out data/eth/stiffness_rho0.15.npz --rho 0.15
# Q1 statistics and the tensor bound on every label
python scripts/analyze_q1.py --kappa data/gen1M/kappa.npz --stiff data/gen1M/stiffness_rho0.15.npz
python scripts/check_tensor_bound.py --data data/gen1M --rhos 0.05 0.15 0.30
```

**Full 3D (voxel FE) checks** (`slurm/voxel*.sbatch`)

```bash
python scripts/voxel_check.py --data data/gen1M --out runs/voxel_check.npz                 # 60 structures x 3 densities
python scripts/voxel_check.py --data data/gen1M --rerun runs/voxel_check.npz --only-violators --res-scale 1.5 \
  --out runs/voxel_violators_hires.npz                                                      # violators on a finer grid
python scripts/voxel_check.py --data data/gen1M --n-random 1000 --n-decoupled 0 --rhos 0.15 --seed 1 \
  --out runs/voxel_gen1000.npz
python scripts/fit_fidelity.py --runs runs/voxel_check.npz                                  # strut -> 3D-model correction
python scripts/indep_check.py --data data/gen1M --n-struct 10 --res 96                      # independent FE (scikit-fem)
```

**Surrogates (Q2)** (`slurm/h2_extrap.sbatch`, `slurm/mlp_feats.sbatch`)

```bash
python scripts/build_graphs.py --data data/gen1M            # -> data/gen1M/graphs.npz
python scripts/build_features.py --data data/gen1M          # physics features for the MLP baseline
python scripts/train_surrogate.py --graphs data/gen1M/graphs.npz --model gnn --targets joint --out runs/gnn_joint
python scripts/train_surrogate.py --graphs data/gen1M/graphs.npz --model mlp --targets joint --out runs/mlp_joint
python scripts/train_surrogate.py --graphs data/gen1M/graphs.npz --model gnn --targets joint --split extrap --out runs/gnn_joint_extrap
# joint vs separate training, 5 seeds (H2), then the paired statistics
for s in 0 1 2 3 4; do for t in kappa stiff joint; do
  python scripts/train_surrogate.py --graphs data/gen1M/graphs.npz --model gnn --targets $t --max-train 200000 \
    --seed $s --out runs/h2s_gnn_${t}_s$s
done; done
python scripts/h2_stats.py --runs runs --prefix h2s_gnn --seeds 0 1 2 3 4
```

Splits: `topology` holds out whole topologies; `extrap` holds out the 10% most-decoupled topologies.

**Steering (Q3)** (`slurm/q3v3*.sbatch`, `slurm/q3ppo.sbatch`, `slurm/q3kf.sbatch`, `slurm/q3eth_vox.sbatch`)

```bash
python scripts/encode_eth.py --eth data/eth --weights vae_weights               # -> data/eth/eth_latent.npz
python scripts/train_latent_surrogate.py --latent data/eth/eth_latent.npz --out runs/latent_surr
# 7 methods: random, cmaes, policy_exact, policy_surrogate, ppo_exact, ppo_surrogate, gradient
python scripts/steer.py --latent data/eth/eth_latent.npz --weights vae_weights \
  --surrogate runs/latent_surr/latent_surrogate.pt --out runs/steer_v3/cross_decoupled \
  --objectives cross_decoupled --budget 10000 --batch 200 --seeds 0 1 2 3 4 5 6 7 8 9
#   objectives: shear_efficiency, cross_decoupled, cross_kfloor (conductivity floor along x),
#   and with --targets: target_inside, target_edge, target_beyond_data, target_beyond_bound
python scripts/export_designs.py --steer runs/steer_v3/cross_decoupled/steer_results.npz --weights vae_weights \
  --out runs/steer_v3/designs_cross.npz --objectives cross_decoupled --top 20
python scripts/export_eth_best.py --latent data/eth/eth_latent.npz --weights vae_weights --out runs/steer_v3 --top 20
python scripts/voxel_designs.py --designs runs/steer_v3/designs_shear.npz runs/steer_v3/designs_cross.npz \
  --out runs/steer_v3/voxel_designs.npz --res 128
python scripts/vae_check.py --eth data/eth/raw/data --ours data/gen1M --weights vae_weights   # VAE sanity checks
python scripts/audit_validity.py --steer runs/steer_v3/cross_decoupled/steer_results.npz --weights vae_weights
```

**Figures and 3D views**

```bash
python scripts/figure_data.py --ours data/gen1M --eth data/eth --runs runs --out runs/figdata.tar.gz   # -> results/figdata
python scripts/export_extremes.py --runs runs --weights vae_weights --out results/extremes.npz
python scripts/make_figures.py --figdata results/figdata --extremes results/extremes.npz --out figures
python scripts/export_vtk.py --extremes results/extremes.npz --out vtk     # open in ParaView, Filters > Tube
python scripts/viewer_data.py results/extremes.npz viewer.json && python scripts/viewer_html.py viewer.json viewer.html
```

`make_figures.py` needs only the files in `results/` (a few seconds on a laptop).

## Cluster scripts

`slurm/` holds the exact batch scripts used on the USC RCI cluster. Partitions and resources are that cluster's.
Before submitting, set the paths they read and make a `logs/` folder in the submit directory:

```bash
export REPO=$PWD DATA=/path/to/data RUNS=/path/to/runs ENV_ML=/path/to/torch-env ENV_FE=/path/to/pyamg-env
mkdir -p logs && sbatch slurm/q3v3.sbatch
```

## Credits

The design space, dataset generator, base lattices, node layout and pretrained VAE are from Zheng, Karapiperis,
Kumar & Kochmann, "Unifying the design space and optimizing linear and nonlinear truss metamaterials by generative
modeling", Nat. Commun. 14, 7563 (2023), [github.com/li-zhengz/UnifyingTrussDesignSpace](https://github.com/li-zhengz/UnifyingTrussDesignSpace)
(MIT licence). See `THIRD_PARTY_NOTICES.md`.

## License

MIT, see `LICENSE`. Files from Zheng et al. keep their MIT licence and copyright notice.

## Documents

`docs/proposal.pdf` (project proposal), `docs/slides.pptx` (final presentation) and `docs/report.pdf` (final report).
