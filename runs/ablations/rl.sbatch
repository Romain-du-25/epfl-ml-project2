#!/bin/bash
# =============================================================================
# One RL experiment on Kuma (SCITAS): the fixed RL stage on top of one of our SFT checkpoints, then evaluation.
# Needs the RL problems built once beforehand (on the login node, it downloads): python -m scripts.prepare_data --rl
#
# Usage (from the repository root on Kuma):
#   NAME=rl_mm4 SFT_TAG=sft_mm4_nosmol MATH=1e7 CODE=1e7 sbatch runs/rl.sbatch
#
#   NAME     a short name for this experiment                         (required)
#   SFT_TAG  the SFT checkpoint to start from, e.g. sft_mm4_nosmol     (required)
#   MATH     RL tokens on math problems                                (default 1e7)
#   CODE     RL tokens on code problems                                (default 1e7)
#
# Cost: C_RL ~ 1.35 x 7.74e8 FLOPs per RL token on a d12, i.e. ~0.35% of the budget per 1e7 tokens.
# Results: results/rl/<NAME>.json, results/rl/<NAME>_outputs.jsonl, log in rl-<jobid>.out
# =============================================================================
#SBATCH --job-name=rl
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s                 # our account (qos academic) is not allowed on h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8                # the code rewards run programs in parallel
#SBATCH --mem=46G                        # l40s allows at most ~5.9 GB per CPU core
#SBATCH --time=12:00:00
#SBATCH --output=rl-%j.out

set -e
: "${NAME:?set NAME=<a short name for this experiment>}"
: "${SFT_TAG:?set SFT_TAG=<the SFT checkpoint to start from, e.g. sft_mm4_nosmol>}"
MATH="${MATH:-1e7}"
CODE="${CODE:-1e7}"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
export OMP_NUM_THREADS=1

source .venv/bin/activate
mkdir -p results/rl

echo "=== RL experiment '$NAME' | from: sft:$SFT_TAG | math tokens: $MATH | code tokens: $CODE"
python -m scripts.chat_rl --source sft --model-tag="$SFT_TAG" --output-tag="$NAME" \
    --math-tokens="$MATH" --code-tokens="$CODE" --run=dummy

python -m scripts.evaluate --model "rl:$NAME" \
    --output "results/rl/$NAME.json" --save-outputs "results/rl/${NAME}_outputs.jsonl"
echo "=== done: results/rl/$NAME.json"
