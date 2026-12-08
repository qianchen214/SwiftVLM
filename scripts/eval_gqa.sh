#!/usr/bin/env bash
# GQA testdev-balanced (12578 questions), LLaVA-1.5-7B + SwiftVLM; metric: exact match (LLaVA GQA).
#   CUDA_VISIBLE_DEVICES=0,1 bash scripts/eval_gqa.sh                        # default_budget in the YAML (currently avg_192)
#   SAVE_NAME=swiftvlm_avg128 bash scripts/eval_gqa.sh --budget avg_128
#   SAVE_NAME=vanilla bash scripts/eval_gqa.sh --method vanilla
# Extra arguments go to llava.eval.model_vqa_loader; --r1 .. --r4 / --layers override the YAML settings. SAVE_NAME only sets the output directory name.
# Output: $OUTPUT_ROOT/gqa/$SAVE_NAME (rerunning with the same name overwrites it).
# score.json reports num_scored / num_questions; only answered questions are scored.
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL_PATH=${MODEL_PATH:-liuhaotian/llava-v1.5-7b}
DATA_ROOT=${DATA_ROOT:-playground/data}
OUTPUT_ROOT=${OUTPUT_ROOT:-outputs}
SAVE_NAME=${SAVE_NAME:-swiftvlm_avg192}
IFS=',' read -ra GPULIST <<< "${CUDA_VISIBLE_DEVICES:-0}"
CHUNKS=${#GPULIST[@]}

DATA=$DATA_ROOT/eval/gqa
OUT=$OUTPUT_ROOT/gqa/$SAVE_NAME
mkdir -p "$OUT/chunks"
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT

pids=()
for IDX in $(seq 0 $((CHUNKS-1))); do
    CUDA_VISIBLE_DEVICES=${GPULIST[$IDX]} python -m llava.eval.model_vqa_loader \
        --model-path "$MODEL_PATH" \
        --question-file "$DATA/llava_gqa_testdev_balanced.jsonl" \
        --image-folder "$DATA/data/images" \
        --answers-file "$OUT/chunks/${CHUNKS}_${IDX}.jsonl" \
        --num-chunks $CHUNKS --chunk-idx $IDX \
        --conv-mode vicuna_v1 --prompt-format instruction_first --temperature 0 \
        --method swiftvlm "$@" &
    pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done

for IDX in $(seq 0 $((CHUNKS-1))); do cat "$OUT/chunks/${CHUNKS}_${IDX}.jsonl"; done > "$OUT/answers.jsonl"

python -m llava.eval.eval_gqa \
    --questions-file "$DATA/data/testdev_balanced_questions.json" \
    --result-file "$OUT/answers.jsonl" \
    --output-file "$OUT/score.json" --allow-missing
