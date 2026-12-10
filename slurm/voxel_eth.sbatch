#!/bin/bash
# Voxel FE of 1000 random ETH structures at rho = 0.15 (multi-fidelity data for the Q3 design space).
#SBATCH --job-name=vox_eth
#SBATCH --partition=gpu-v100-16gb
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=0
#SBATCH --time=48:00:00
#SBATCH --output=logs/vox_eth_%j.out
source ~/.bashrc
: "${REPO:?export REPO (this repo), DATA (datasets), RUNS (outputs), ENV_ML (torch env), ENV_FE (pyamg env) first}"
conda activate $ENV_FE
cd $REPO
E=$DATA/eth
python -W error scripts/voxel_check.py --data $E/raw/data --labels $E --n-random 1000 --n-decoupled 0 --rhos 0.15 \
  --out $RUNS/voxel_eth1000.npz
