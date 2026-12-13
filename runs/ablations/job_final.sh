#!/bin/bash
#SBATCH --job-name=final
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=12:00:00
export NANOCHAT_BASE_DIR=$HOME/nanochat
cd ~/epfl-ml-project2
SKIP_ENV=1 SKIP_DATA=1 bash runs/experiment.sh
