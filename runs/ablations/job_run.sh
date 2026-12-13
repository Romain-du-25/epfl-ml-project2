#!/bin/bash
#SBATCH --job-name=exp
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=02:00:00
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR=$HOME/nanochat
cd ~/epfl-ml-project2
source .venv/bin/activate
TAG=${TAG:?set TAG}; MIXTURE=${MIXTURE:?set MIXTURE}
DEPTH=${DEPTH:-8}; ITERS=${ITERS:-1920}; BS=${BS:-256}

python -m scripts.base_train --depth=$DEPTH --max-seq-len=1024 --window-pattern=L \
  --mixture="$MIXTURE" --num-iterations=$ITERS --batch-size=$BS \
  --device-batch-size=32 --model-tag=$TAG --run=dummy

python -m scripts.chat_sft --model-tag=$TAG --output-tag=$TAG \
  --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
  --device-batch-size=32 --val-every=0 --save-every=100 --run=dummy

mkdir -p results
python -m scripts.evaluate --model sft:$TAG --output results/$TAG.json
