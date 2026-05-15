#!/usr/bin/env bash
set -euo pipefail

# Fast run for DRKG(MedIngram:100):
# - 3 GPUs in parallel
# - each GPU handles one shot: 0shot / 1shot / 3shot
# - each shot runs 2 settings: ULTRA and LiteLink(full)
#
# Usage:
#   bash script/run_drkg_quick_3shot.sh /path/to/ProLINK 0,1,2 ckpts/ultra_3g.pth

ROOT_DIR="${1:-$(pwd)}"
GPU_IDS_RAW="${2:-0,1,2}"
CKPT_PATH="${3:-ckpts/ultra_3g.pth}"
STAGGER_SECONDS="${STAGGER_SECONDS:-5}"
EVAL_SPLITS="${EVAL_SPLITS:-test}"
BATCH_SIZE="${BATCH_SIZE:-1}"
EVAL_LIMIT="${EVAL_LIMIT:-100}"
DEFAULT_PYTHON="/home/yuwei/miniconda3/envs/prolink/bin/python"
if [[ -z "${PYTHON_BIN:-}" && -x "$DEFAULT_PYTHON" ]]; then
  PYTHON_BIN="$DEFAULT_PYTHON"
else
  PYTHON_BIN="${PYTHON_BIN:-python}"
fi

run_python() {
  env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$PYTHON_BIN" "$@"
}

IFS=',' read -r -a GPU_IDS <<< "$GPU_IDS_RAW"
if [[ "${#GPU_IDS[@]}" -lt 3 ]]; then
  echo "[Error] Need 3 GPU ids, e.g. 0,1,2"
  exit 1
fi

cd "$ROOT_DIR"
mkdir -p script results output

if [[ "$CKPT_PATH" != /* ]]; then
  CKPT_PATH="$ROOT_DIR/$CKPT_PATH"
fi
FEWSHOT_ROOT="$ROOT_DIR/ingram_fewshot_ds"
LLM_ROOT="$ROOT_DIR/llmoutput"

echo "[Info] Python: $PYTHON_BIN"
echo "[Info] CKPT: $CKPT_PATH"
echo "[Info] Eval splits: $EVAL_SPLITS"
echo "[Info] Batch size: $BATCH_SIZE"
echo "[Info] Eval limit: $EVAL_LIMIT target triples per split"
run_python -c "from torch_geometric.data import Data; print('[Info] PyG import ok')"

REQ_FILES=(
  "llmoutput/DRKG-r2t-gpt4-d&e_1-refer.json"
  "ingram_fewshot_ds/MedIngram_100-1shot-v1.json"
  "ingram/med/100/raw/transductive_train.txt"
)
for f in "${REQ_FILES[@]}"; do
  [[ -f "$f" ]] || { echo "[Error] Missing: $f"; exit 1; }
done

echo "[Info] Preparing MedIngram:100 cache"
run_python -c "from ultra.datasets import MedIngram; MedIngram(root='$ROOT_DIR', version='100'); print('[Info] MedIngram cache ok')"

run_one() {
  local shot="$1"
  local gpu="$2"
  local tag="$3"
  local use_prompt="$4"
  local use_support="$5"

  run_python script/run_fewshot.py \
    -c config/inductive/inference.yaml \
    --root "$ROOT_DIR" \
    -d MedIngram:100 \
    -g "$gpu" \
    --gpus "[$gpu]" \
    --ckpt "$CKPT_PATH" \
    --results_file "script/ultra_results_quick_${tag}_${shot}.csv" \
    --fewshot_root "$FEWSHOT_ROOT" \
    --llm_root "$LLM_ROOT" \
    --llm_models gpt4 \
    --input_modes d\&e_1 \
    --output_modes refer \
    --ds_versions v1 \
    --k_shots "$shot" \
    --calib_modes calib_1 \
    --eval_splits "$EVAL_SPLITS" \
    --batch_size "$BATCH_SIZE" \
    --eval_limit "$EVAL_LIMIT" \
    --use_prompt_graph "$use_prompt" \
    --use_support_expansion "$use_support"
}

run_pair_for_shot() {
  local shot="$1"
  local gpu="$2"
  echo "[Run][$shot][GPU $gpu] ULTRA"
  run_one "$shot" "$gpu" "ultra" 0 0
  sleep "$STAGGER_SECONDS"
  echo "[Run][$shot][GPU $gpu] LiteLink(full)"
  run_one "$shot" "$gpu" "litelink" 1 1
}

# 3 parallel workers (one shot per GPU)
echo "[Info] Stagger: ${STAGGER_SECONDS}s between parallel starts"
run_pair_for_shot "0shot" "${GPU_IDS[0]}" &
P0=$!
sleep "$STAGGER_SECONDS"
run_pair_for_shot "1shot" "${GPU_IDS[1]}" &
P1=$!
sleep "$STAGGER_SECONDS"
run_pair_for_shot "3shot" "${GPU_IDS[2]}" &
P2=$!

wait "$P0"
wait "$P1"
wait "$P2"

run_python script/summarize_med_results.py \
  --inputs "script/ultra_results_quick_*.csv" \
  --out_csv "results/med_quick_3shot_summary.csv" \
  --out_md "results/med_quick_3shot_summary.md"

echo "[Done] results/med_quick_3shot_summary.md"
