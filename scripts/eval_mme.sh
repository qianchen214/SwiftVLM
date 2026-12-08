#!/usr/bin/env bash
# MME, 2,374 questions. Prepare the data using data/prepare_mme.py.
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL_PATH=${MODEL_PATH:-liuhaotian/llava-v1.5-7b}
DATA_ROOT=${DATA_ROOT:-playground/data}
OUTPUT_ROOT=${OUTPUT_ROOT:-outputs}
SAVE_NAME=${SAVE_NAME:-swiftvlm_avg192}
IFS=',' read -ra GPULIST <<< "${CUDA_VISIBLE_DEVICES:-0}"
CHUNKS=${#GPULIST[@]}

DATA="$DATA_ROOT/eval/mme"
OUT="$OUTPUT_ROOT/mme/$SAVE_NAME"
if [[ ! -s "$DATA/questions.jsonl" || ! -d "$DATA/images" ]]; then
    echo "MME data is missing at $DATA. See data/README.md." >&2
    exit 1
fi
mkdir -p "$OUT/chunks"
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT

pids=()
for IDX in "${!GPULIST[@]}"; do
    CUDA_VISIBLE_DEVICES=${GPULIST[$IDX]} python -m llava.eval.model_vqa_loader \
        --model-path "$MODEL_PATH" --question-file "$DATA/questions.jsonl" --image-folder "$DATA/images" \
        --answers-file "$OUT/chunks/${CHUNKS}_${IDX}.jsonl" \
        --num-chunks "$CHUNKS" --chunk-idx "$IDX" --method swiftvlm "$@" \
        --conv-mode vicuna_v1 --prompt-format instruction_first --temperature 0 --max_new_tokens 128 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done

for IDX in "${!GPULIST[@]}"; do
    cat "$OUT/chunks/${CHUNKS}_${IDX}.jsonl"
done > "$OUT/answers.jsonl"

python -m llava.eval.eval_mme --question-file "$DATA/questions.jsonl" \
    --result-file "$OUT/answers.jsonl" --output-file "$OUT/score.json"
