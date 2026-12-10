#!/bin/bash
# Q3 v3: steering rerun with the 3D-spanning validity check. One objective per array task (6 nodes in parallel);
# 5 methods x 10 seeds x 10k exact evaluations each. Results: truss_runs/steer_v3/<objective>/
#SBATCH --job-name=q3v3
#SBATCH --partition=defq-64core
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=48:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/q3v3_%A_%a.out
source ~/.bashrc
: "${REPO:?export REPO (this repo), DATA (datasets), RUNS (outputs), ENV_ML (torch env), ENV_FE (pyamg env) first}"
cd $REPO
E=$DATA/eth; R=$RUNS
OBJS=(shear_efficiency cross_decoupled target_inside target_edge target_beyond_data target_beyond_bound)
O=${OBJS[$SLURM_ARRAY_TASK_ID]}
set -e
conda activate $ENV_ML
python -W error scripts/steer.py --latent $E/eth_latent.npz --weights vae_weights --surrogate $R/latent_surr/latent_surrogate.pt \
  --out $R/steer_v3/$O --objectives $O --targets --budget 10000 --batch 200 --seeds 0 1 2 3 4 5 6 7 8 9
