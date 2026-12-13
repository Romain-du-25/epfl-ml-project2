#!/bin/bash
#SBATCH --job-name=sft
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=01:00:00
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR=$HOME/nanochat
cd ~/epfl-ml-project2
source .venv/bin/activate
TAG=${TAG:?set TAG}
python -m scripts.chat_sft --model-tag=$TAG --output-tag=$TAG --load-optimizer 0 \
  --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
  --device-batch-size=32 --val-every=0 --save-every=100 --run=dummy
mkdir -p results
python -m scripts.evaluate --model sft:$TAG --output results/$TAG.json
