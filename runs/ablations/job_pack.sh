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
python -m scripts.chat_sft --model-tag=d12_final --output-tag=d12_final_sft --mixture="gsm8k:4,mbpp:8,tinygsm:1,metamathqa:4" --load-optimizer 0 --device-batch-size=32 --val-every=0 --save-every=100 --run=dummy
mkdir -p results
python -m scripts.evaluate --model sft:d12_final_sft --output results/d12_final_sft.json
python -m scripts.make_submission --model sft:d12_final_sft --runner runs/experiment.sh --out submission
