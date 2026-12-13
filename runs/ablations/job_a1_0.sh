#!/bin/bash
#SBATCH --job-name=a1-0
#SBATCH --account=cs-433
#SBATCH --partition=h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=00:45:00

export NANOCHAT_BASE_DIR=$HOME/nanochat
cd ~/epfl-ml-project2
source .venv/bin/activate

python -m scripts.base_train --run dummy --depth 8 --num-iterations 1920 \
  --batch-size 256 --mixture "fineweb:1.0" --model-tag d8_a1_0
