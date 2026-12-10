#!/bin/bash
# MLP baselines with richer inputs (physics features; raw 27-node encoding), topology + extrapolation splits.
# Runs checkpoint every epoch and resume, so a second chained submission finishes anything cut off.
#SBATCH --job-name=mlp_feats
#SBATCH --partition=OOD_gpu_32gb
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
source ~/.bashrc
: "${REPO:?export REPO (this repo), DATA (datasets), RUNS (outputs), ENV_ML (torch env), ENV_FE (pyamg env) first}"
conda activate $ENV_ML
cd $REPO
G=$DATA/gen1M/graphs.npz
R=$RUNS
T="python -u scripts/train_surrogate.py --graphs $G --epochs 30 --workers 6 --model mlp --targets joint"
( for S in topology extrap; do
    CUDA_VISIBLE_DEVICES=0 $T --features phys --split $S --out $R/mlpphys_joint_$S >> $R/logs/mlpphys_joint_$S.log 2>&1
  done ) &
( for S in topology extrap; do
    CUDA_VISIBLE_DEVICES=1 $T --features raw --split $S --out $R/mlpraw_joint_$S >> $R/logs/mlpraw_joint_$S.log 2>&1
  done ) &
wait
