#!/bin/bash
# =============================================================================
# One SFT experiment on Kuma (SCITAS): SFT from the team's base checkpoint, then evaluation on the validation suite.
# Same settings as Romain's baseline SFT (23.48 on d12_final), so the scores are comparable.
#
# Usage (from the repository root on Kuma):
#   NAME=try1 MIX="gsm8k:8,mbpp:16,tinygsm:2,smoltalk:1" sbatch runs/sft_ablation.sbatch
#   NAME=try2 MIX="..." SFT_ARGS="--init-lr-frac 0.5" sbatch runs/sft_ablation.sbatch
#
#   NAME      a short name for this experiment                        (required)
#   MIX       the SFT mixture, source:epochs,...                       (default: the baseline recipe)
#   BASE_TAG  tag of the pretrained checkpoint                         (default: d12_final)
#   SFT_ARGS  any extra chat_sft flags                                 (optional)
#
# Results: results/sft/<NAME>.json (scores + budget report), results/sft/<NAME>_outputs.jsonl (every answer),
#          log in sft-<jobid>.out. Check progress with: squeue -u $USER
# =============================================================================
#SBATCH --job-name=sft
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s                 # our account (qos academic) is not allowed on h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G                     # l40s allows at most ~5.9 GB per CPU core (8 cores)
#SBATCH --time=03:00:00
#SBATCH --output=sft-%j.out

set -e
: "${NAME:?set NAME=<a short name for this experiment>}"
BASE_TAG="${BASE_TAG:-d12_final}"
MIX="${MIX:-gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1}"
SFT_ARGS="${SFT_ARGS:-}"
DEVICE_BATCH_SIZE="${DEVICE_BATCH_SIZE:-32}"   # memory only; does not change the result (lower to 16 on out-of-memory)
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
export OMP_NUM_THREADS=1

source .venv/bin/activate
mkdir -p results/sft

echo "=== SFT experiment '$NAME' | base: $BASE_TAG | mixture: $MIX | extra: $SFT_ARGS"
python -m scripts.chat_sft \
    --model-tag="$BASE_TAG" --output-tag="sft_$NAME" \
    --load-optimizer 0 \
    --mixture="$MIX" \
    --device-batch-size=$DEVICE_BATCH_SIZE \
    --val-every=-1 --save-every=100 \
    --run=dummy \
    $SFT_ARGS

python -m scripts.evaluate --model "sft:sft_$NAME" \
    --output "results/sft/$NAME.json" --save-outputs "results/sft/${NAME}_outputs.jsonl"
echo "=== done: results/sft/$NAME.json"
