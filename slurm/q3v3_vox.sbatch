#!/bin/bash
# Q3 v3, after the steering array: decode the top-20 unique designs for shear and cross, voxel FE of them
# and of the standard lattices at rho = 0.15. Submit with --dependency=afterok:<array job id>.
#SBATCH --job-name=q3v3vox
#SBATCH --partition=defq-64core
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=48:00:00
#SBATCH --output=logs/q3v3vox_%j.out
source ~/.bashrc
: "${REPO:?export REPO (this repo), DATA (datasets), RUNS (outputs), ENV_ML (torch env), ENV_FE (pyamg env) first}"
cd $REPO
R=$RUNS; S=$R/steer_v3
set -e
conda activate $ENV_ML
python -W error scripts/export_designs.py --steer $S/shear_efficiency/steer_results.npz --weights vae_weights \
  --out $S/designs_shear.npz --objectives shear_efficiency --top 20
python -W error scripts/export_designs.py --steer $S/cross_decoupled/steer_results.npz --weights vae_weights \
  --out $S/designs_cross.npz --objectives cross_decoupled --top 20
conda activate $ENV_FE
python -W error scripts/voxel_designs.py --designs $S/designs_shear.npz $S/designs_cross.npz --out $S/voxel_designs.npz --res 128
