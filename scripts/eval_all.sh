#!/usr/bin/env bash
# Run all six benchmarks in turn with the same SAVE_NAME and arguments; --r1 .. --r4 / --layers override the YAML settings.
#   CUDA_VISIBLE_DEVICES=0,1 bash scripts/eval_all.sh                        # default_budget in the YAML (currently avg_192)
#   SAVE_NAME=swiftvlm_avg128 bash scripts/eval_all.sh --budget avg_128
#   SAVE_NAME=vanilla bash scripts/eval_all.sh --method vanilla
# Scores: $OUTPUT_ROOT/{textvqa,gqa,refcoco,refcoco_plus,refcocog,mme}/$SAVE_NAME/score.json.
set -euo pipefail
cd "$(dirname "$0")/.."

for b in textvqa gqa refcoco refcoco_plus refcocog mme; do
    echo "================ $b ================"
    bash scripts/eval_$b.sh "$@"
done
