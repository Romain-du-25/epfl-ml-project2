#!/bin/bash
#SBATCH --job-name=pack
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=01:30:00
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR=$HOME/nanochat
cd ~/epfl-ml-project2
source .venv/bin/activate
mkdir -p results
python -m scripts.make_submission --model sft:d12_final_sft_r2 --runner runs/experiment.sh --out submission
