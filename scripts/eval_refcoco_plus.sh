#!/usr/bin/env bash
# RefCOCO+ val, full split (metadata-refcoco+-val.json, built by scripts/prepare_refcoco.sh), LLaVA-1.5-7B + SwiftVLM.
# metric: Acc@0.5 (correct / total).
#   CUDA_VISIBLE_DEVICES=0,1 bash scripts/eval_refcoco_plus.sh               # default_budget in the YAML (currently avg_192)
#   SAVE_NAME=swiftvlm_avg128 bash scripts/eval_refcoco_plus.sh --budget avg_128
#   SAVE_NAME=vanilla bash scripts/eval_refcoco_plus.sh --method vanilla
# Extra arguments go to llava.eval.model_refcoco; --r1 .. --r4 / --layers override the YAML settings. SAVE_NAME only sets the output directory name.
# Output: $OUTPUT_ROOT/refcoco_plus/$SAVE_NAME (rerunning with the same name overwrites it).
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL_PATH=${MODEL_PATH:-liuhaotian/llava-v1.5-7b}
DATA_ROOT=${DATA_ROOT:-playground/data}
OUTPUT_ROOT=${OUTPUT_ROOT:-outputs}
SAVE_NAME=${SAVE_NAME:-swiftvlm_avg192}
IFS=',' read -ra GPULIST <<< "${CUDA_VISIBLE_DEVICES:-0}"
CHUNKS=${#GPULIST[@]}

ANN=$DATA_ROOT/subsets/refcoco_val/metadata-refcoco+-val.json
OUT=$OUTPUT_ROOT/refcoco_plus/$SAVE_NAME
mkdir -p "$OUT/chunks"
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT

pids=()
for IDX in $(seq 0 $((CHUNKS-1))); do
    CUDA_VISIBLE_DEVICES=${GPULIST[$IDX]} python -m llava.eval.model_refcoco \
        --model-path "$MODEL_PATH" \
        --annotation-file "$ANN" \
        --image-root "$DATA_ROOT/coco" \
        --answers-file "$OUT/chunks/${CHUNKS}_${IDX}.jsonl" \
        --num-chunks $CHUNKS --chunk-idx $IDX \
        --conv-mode vicuna_v1 \
        --method swiftvlm "$@" &
    pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done

for IDX in $(seq 0 $((CHUNKS-1))); do cat "$OUT/chunks/${CHUNKS}_${IDX}.jsonl"; done > "$OUT/answers.jsonl"

python -m llava.eval.eval_refcoco \
    --annotation-file "$ANN" \
    --result-file "$OUT/answers.jsonl" \
    --output-file "$OUT/score.json"
