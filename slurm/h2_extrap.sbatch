#!/bin/bash
# H2 (5 seeds, plain GNN, 200k train) + extrapolation split, on OOD_gpu_32gb.
# Runs checkpoint every epoch and resume, so a second chained submission finishes anything cut off.
#SBATCH --job-name=h2_extrap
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
T="python -u scripts/train_surrogate.py --graphs $G --epochs 30 --workers 6"
h2() {  # gpu seed
  for TG in kappa stiff joint; do
    CUDA_VISIBLE_DEVICES=$1 $T --model gnn --targets $TG --split topology --max-train 200000 --seed $2 \
      --out $R/h2s_gnn_${TG}_s$2 >> $R/logs/h2s_gnn_${TG}_s$2.log 2>&1
  done
}
( CUDA_VISIBLE_DEVICES=0 $T --model gnn --targets joint --split extrap --out $R/gnn_joint_extrap >> $R/logs/gnn_joint_extrap.log 2>&1
  h2 0 0; h2 0 1 ) &
( CUDA_VISIBLE_DEVICES=1 $T --model mlp --targets joint --split extrap --out $R/mlp_joint_extrap >> $R/logs/mlp_joint_extrap.log 2>&1
  h2 1 2; h2 1 3; h2 1 4 ) &
wait
