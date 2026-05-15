#!/usr/bin/env bash
set -euo pipefail

# Inductive-safe MedIngram finetuning:
# - trains on ingram/med/100/raw/transductive_train.txt
# - selects best epoch on inf_valid.txt
# - does not evaluate or filter with inf_test.txt
#
# Usage:
#   bash script/run_med_finetune.sh /path/to/NLP_Pro2 6 ckpts/ultra_3g.pth 3
#
# Args:
#   $1: project root (default: current dir)
#   $2: GPU id (default: 6)
#   $3: initial checkpoint path (default: ckpts/ultra_3g.pth)
#   $4: finetuning epochs (default: 3)

ROOT_DIR="${1:-$(pwd)}"
GPU_ID="${2:-6}"
CKPT_PATH="${3:-ckpts/ultra_3g.pth}"
EPOCHS="${4:-3}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_NEGATIVE="${NUM_NEGATIVE:-64}"
BPE="${BPE:-null}"
VALID_LIMIT="${VALID_LIMIT:-1000}"
TRAIN_SCOPE="${TRAIN_SCOPE:-entity_mlp}"
SAVE_CKPT="${SAVE_CKPT:-ckpts/med_ingram100_finetuned.pth}"

DEFAULT_PYTHON="/home/yuwei/miniconda3/envs/prolink/bin/python"
if [[ -z "${PYTHON_BIN:-}" && -x "$DEFAULT_PYTHON" ]]; then
  PYTHON_BIN="$DEFAULT_PYTHON"
else
  PYTHON_BIN="${PYTHON_BIN:-python}"
fi

run_python() {
  env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$PYTHON_BIN" "$@"
}

cd "$ROOT_DIR"

if [[ "$CKPT_PATH" != /* ]]; then
  CKPT_PATH="$ROOT_DIR/$CKPT_PATH"
fi

REQ_FILES=(
  "$CKPT_PATH"
  "ingram/med/100/raw/transductive_train.txt"
  "ingram/med/100/raw/inference_graph.txt"
  "ingram/med/100/raw/inf_valid.txt"
)
for f in "${REQ_FILES[@]}"; do
  if [[ ! -f "$f" ]]; then
    echo "[Error] Required file missing: $f"
    exit 1
  fi
done

mkdir -p ckpts output

echo "[Info] Root: $ROOT_DIR"
echo "[Info] GPU: $GPU_ID"
echo "[Info] Initial CKPT: $CKPT_PATH"
echo "[Info] Epochs: $EPOCHS"
echo "[Info] Batch size: $BATCH_SIZE"
echo "[Info] Num negative: $NUM_NEGATIVE"
echo "[Info] Batches per epoch: $BPE"
echo "[Info] Valid limit: $VALID_LIMIT"
echo "[Info] Train scope: $TRAIN_SCOPE"
echo "[Info] Save CKPT: $SAVE_CKPT"
echo "[Info] Python: $PYTHON_BIN"

run_python script/finetune_med_ingram.py \
  -c config/inductive/inference.yaml \
  --root "$ROOT_DIR" \
  --dataset MedIngram \
  --version 100 \
  --gpus "[$GPU_ID]" \
  --ckpt "$CKPT_PATH" \
  --epochs "$EPOCHS" \
  --bpe "$BPE" \
  --batch_size "$BATCH_SIZE" \
  --num_negative "$NUM_NEGATIVE" \
  --valid_limit "$VALID_LIMIT" \
  --train_scope "$TRAIN_SCOPE" \
  --save_ckpt "$SAVE_CKPT"

echo "[Done] Finetuned checkpoint saved to: $SAVE_CKPT"
