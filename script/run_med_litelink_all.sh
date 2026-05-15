#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash script/run_med_litelink_all.sh /path/to/ProLINK 0,1,2 ckpts/ultra_3g.pth
#
# Args:
#   $1: project root (default: current dir)
#   $2: gpu ids for 3 parallel ablations, comma-separated (default: 0,1,2)
#   $3: checkpoint path (default: ckpts/ultra_3g.pth)

ROOT_DIR="${1:-$(pwd)}"
GPU_IDS_RAW="${2:-0,1,2}"
CKPT_PATH="${3:-ckpts/ultra_3g.pth}"
STAGGER_SECONDS="${STAGGER_SECONDS:-5}"
EVAL_SPLITS="${EVAL_SPLITS:-test}"
BATCH_SIZE="${BATCH_SIZE:-1}"
EVAL_LIMIT="${EVAL_LIMIT:-1000}"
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
FEWSHOT_ROOT="$ROOT_DIR/ingram_fewshot_ds"
LLM_ROOT="$ROOT_DIR/llmoutput"

echo "[Info] Root: $ROOT_DIR"
echo "[Info] GPUs: $GPU_IDS_RAW"
echo "[Info] CKPT: $CKPT_PATH"
echo "[Info] Eval splits: $EVAL_SPLITS"
echo "[Info] Batch size: $BATCH_SIZE"
echo "[Info] Eval limit: $EVAL_LIMIT target triples per split"

REQ_FILES=(
  "llmoutput/DRKG-r2t-gpt4-d&e_1-refer.json"
  "ingram_fewshot_ds/MedIngram_100-1shot-v1.json"
  "ingram/med/100/raw/transductive_train.txt"
)
for f in "${REQ_FILES[@]}"; do
  if [[ ! -f "$f" ]]; then
    echo "[Error] Required file missing: $f"
    echo "Please prepare data/LLM files first."
    exit 1
  fi
done

mkdir -p results output

echo "[Info] Python: $PYTHON_BIN"
run_python -c "from torch_geometric.data import Data; print('[Info] PyG import ok')"
echo "[Info] Preparing MedIngram:100 cache"
run_python -c "from ultra.datasets import MedIngram; MedIngram(root='$ROOT_DIR', version='100'); print('[Info] MedIngram cache ok')"

IFS=',' read -r -a GPU_IDS <<< "$GPU_IDS_RAW"
if [[ "${#GPU_IDS[@]}" -lt 3 ]]; then
  echo "[Error] Please provide at least 3 GPU ids, e.g. 0,1,2"
  exit 1
fi

run_and_tag() {
  local tag="$1"
  local use_prompt="$2"
  local use_support="$3"
  local gpu_id="$4"
  local out_file="script/ultra_results_med_${tag}.csv"

  echo "[Run] ${tag} on GPU ${gpu_id} (prompt=${use_prompt}, support=${use_support})"
  run_python script/run_fewshot.py \
    -c config/inductive/inference.yaml \
    --root "$ROOT_DIR" \
    -d MedIngram:100 \
    -g "$gpu_id" \
    --gpus "[$gpu_id]" \
    --ckpt "$CKPT_PATH" \
    --results_file "$out_file" \
    --fewshot_root "$FEWSHOT_ROOT" \
    --llm_root "$LLM_ROOT" \
    --llm_models gpt4 \
    --input_modes d\&e_1 \
    --output_modes refer \
    --ds_versions v1,v2,v3 \
    --k_shots 3shot,1shot,0shot \
    --calib_modes calib_1 \
    --eval_splits "$EVAL_SPLITS" \
    --batch_size "$BATCH_SIZE" \
    --eval_limit "$EVAL_LIMIT" \
    --use_prompt_graph "$use_prompt" \
    --use_support_expansion "$use_support"

  echo "[Done] Saved $out_file"
}

# 3 minimal ablations in parallel on 3 GPUs
echo "[Info] Stagger: ${STAGGER_SECONDS}s between parallel starts"
run_and_tag "ultra_only" 0 0 "${GPU_IDS[0]}" &
PID1=$!
sleep "$STAGGER_SECONDS"
run_and_tag "ultra_plus_prompt" 1 0 "${GPU_IDS[1]}" &
PID2=$!
sleep "$STAGGER_SECONDS"
run_and_tag "litelink_full" 1 1 "${GPU_IDS[2]}" &
PID3=$!

wait "$PID1"
wait "$PID2"
wait "$PID3"
echo "[Info] All 3 ablations finished."

# Summarize to final files
run_python script/summarize_med_results.py \
  --inputs "script/ultra_results_med_*.csv" \
  --out_csv "results/med_litelink_summary.csv" \
  --out_md "results/med_litelink_summary.md"

run_python script/build_final_report.py \
  --reference_csv "results/reference_prolink_ingram_hits10_extracted.csv" \
  --med_md "results/med_litelink_summary.md" \
  --out "results/final_litelink_report.md"

echo "[Final] See:"
echo "  - results/final_litelink_report.md"
echo "  - results/med_litelink_summary.md"
echo "  - results/med_litelink_summary.csv"
