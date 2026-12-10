#!/bin/bash
# Voxel-FE check of the strut-level labels: 60 structures x 3 densities, whole CPU node.
#SBATCH --job-name=voxel_chk
#SBATCH --partition=defq-64core
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
source ~/.bashrc
: "${REPO:?export REPO (this repo), DATA (datasets), RUNS (outputs), ENV_ML (torch env), ENV_FE (pyamg env) first}"
conda activate $ENV_FE
cd $REPO
python -W error scripts/voxel_check.py --data $DATA/gen1M --out $RUNS/voxel_check.npz
