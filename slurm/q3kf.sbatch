#!/bin/bash
# Q3: cross decoupling with a conductivity floor along x (kappa_11/k_s >= 0.025, half of a cubic lattice's), all seven
# methods x 10 seeds x 10k exact evaluations; then voxel FE (rho = 0.15, n = 128) of the top-20 distinct designs.
# Results: truss_runs/steer_v3_kfloor/
#SBATCH --job-name=q3kf
#SBATCH --partition=OOD_gpu_32gb,defq-64core,defq-48core
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --output=logs/q3kf_%j.out
source ~/.bashrc
: "${REPO:?export REPO (this repo), DATA (datasets), RUNS (outputs), ENV_ML (torch env), ENV_FE (pyamg env) first}"
cd $REPO
E=$DATA/eth; R=$RUNS; S=$R/steer_v3_kfloor
set -e
conda activate $ENV_ML
python -W error scripts/steer.py --latent $E/eth_latent.npz --weights vae_weights --surrogate $R/latent_surr/latent_surrogate.pt \
  --out $S --workers $(nproc) --objectives cross_kfloor \
  --methods random cmaes policy_exact policy_surrogate ppo_exact ppo_surrogate gradient \
  --budget 10000 --batch 200 --seeds 0 1 2 3 4 5 6 7 8 9
python -W error scripts/export_designs.py --steer $S/steer_results.npz --weights vae_weights \
  --out $S/designs_kfloor.npz --objectives cross_kfloor --top 20
conda activate $ENV_FE
python -W error scripts/voxel_designs.py --designs $S/designs_kfloor.npz --out $S/voxel_kfloor.npz --res 128
