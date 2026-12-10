#!/bin/bash
# Voxel FE of 1000 random structures of our set at rho = 0.15, then the sharp-bound violators of the first
# voxel study rerun at 1.5x resolution (is the violation real or discretization?).
#SBATCH --job-name=vox_gen
#SBATCH --partition=gpu-v100-16gb
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=0
#SBATCH --time=48:00:00
#SBATCH --output=logs/vox_gen_%j.out
source ~/.bashrc
: "${REPO:?export REPO (this repo), DATA (datasets), RUNS (outputs), ENV_ML (torch env), ENV_FE (pyamg env) first}"
conda activate $ENV_FE
cd $REPO
G=$DATA/gen1M; R=$RUNS
python -W error scripts/voxel_check.py --data $G --rerun $R/voxel_check.npz --only-violators --res-scale 1.5 \
  --out $R/voxel_violators_hires.npz
python -W error scripts/voxel_check.py --data $G --n-random 1000 --n-decoupled 0 --rhos 0.15 --seed 1 \
  --out $R/voxel_gen1000.npz
