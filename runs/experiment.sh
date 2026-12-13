#!/bin/bash
# Final experiment runner: d12, FineMath/CodeParrot pretraining mixture, 32 tokens/param, SFT, evaluation.
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:-d12_final}"
SFT_TAG="${SFT_TAG:-$TAG}"
ITERS="${ITERS:-6720}"
SKIP_ENV="${SKIP_ENV:-}"     # set to 1 if the environment is already installed (no internet)
SKIP_DATA="${SKIP_DATA:-}"   # set to 1 if data and tokenizer are already built
mkdir -p "$NANOCHAT_BASE_DIR"

if [ -z "$SKIP_ENV" ]; then
  command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  [ -d ".venv" ] || uv venv
  uv sync --extra gpu
fi
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

if [ -z "$SKIP_DATA" ]; then
  python -m scripts.prepare_data --config configs/data/example_math_code.json
  python -m scripts.tok_train
fi

$LAUNCH scripts.base_train $SEP \
    --depth=12 --max-seq-len=1024 --window-pattern=L \
    --mixture="finemath:0.6,codeparrot:0.4" \
    --num-iterations=$ITERS --batch-size=512 --device-batch-size=32 \
    --model-tag=$TAG --run=$WANDB_RUN

$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$SFT_TAG \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,metamathqa:4" --load-optimizer 0 \
    --device-batch-size=32 --val-every=0 --save-every=100 --run=$WANDB_RUN

mkdir -p results
$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output results/${SFT_TAG}.json

python -m scripts.make_submission --model sft:$SFT_TAG --runner runs/experiment.sh --out submission