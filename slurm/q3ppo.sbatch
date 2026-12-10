#!/bin/bash
# Q3: PPO rows (exact and surrogate reward), same budget, batch and seeds as steer_v3. One objective per array task.
# Results: truss_runs/steer_v3_ppo/<objective>/
#SBATCH --job-name=q3ppo
#SBATCH --partition=OOD_gpu_32gb,OOD_test,defq-64core,defq-48core
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/q3ppo_%A_%a.out
source ~/.bashrc
: "${REPO:?export REPO (this repo), DATA (datasets), RUNS (outputs), ENV_ML (torch env), ENV_FE (pyamg env) first}"
cd $REPO
E=$DATA/eth; R=$RUNS
OBJS=(shear_efficiency cross_decoupled target_inside target_edge target_beyond_data target_beyond_bound)
O=${OBJS[$SLURM_ARRAY_TASK_ID]}
set -e
conda activate $ENV_ML
python -W error scripts/steer.py --latent $E/eth_latent.npz --weights vae_weights --surrogate $R/latent_surr/latent_surrogate.pt \
  --out $R/steer_v3_ppo/$O --workers $(nproc) --objectives $O --targets --methods ppo_exact ppo_surrogate \
  --budget 10000 --batch 200 --seeds 0 1 2 3 4 5 6 7 8 9
