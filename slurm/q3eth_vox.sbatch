#!/bin/bash
# Fair 3D comparison: voxel FE (rho = 0.15, n = 128) of the 20 best ETH structures for shear and for cross
# (ranked by the strut model), plus the standard lattices. Compare with steer_v3/voxel_designs.npz.
#SBATCH --job-name=q3ethvox
#SBATCH --partition=OOD_gpu_32gb,OOD_test,defq-64core,defq-48core
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --output=logs/q3ethvox_%j.out
source ~/.bashrc
: "${REPO:?export REPO (this repo), DATA (datasets), RUNS (outputs), ENV_ML (torch env), ENV_FE (pyamg env) first}"
cd $REPO
E=$DATA/eth; S=$RUNS/steer_v3
set -e
conda activate $ENV_ML
python -W error scripts/export_eth_best.py --latent $E/eth_latent.npz --weights vae_weights --out $S --top 20
conda activate $ENV_FE
python -W error scripts/voxel_designs.py --designs $S/designs_eth_shear.npz $S/designs_eth_cross.npz \
  --out $S/voxel_eth_best.npz --res 128
