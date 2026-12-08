#!/usr/bin/env bash
# Single-image inference with LLaVA-1.5-7B + SwiftVLM (wrapper of examples/inference.py).
# Without --budget, default_budget in the YAML is used (currently avg_192 setting).
#   bash scripts/inference.sh                                   # default: examples/example_image.jpg, "What number is on the middle bike?"
#   bash scripts/inference.sh --budget avg_128                  # explicitly select avg_128 setting from the YAML
#   bash scripts/inference.sh --method vanilla --output-file out.json
# The default query includes the TextVQA short-answer instruction; the expected answer is 30.
# All arguments go to examples/inference.py; later --image-file / --query override the example.
set -euo pipefail

MODEL_PATH=${MODEL_PATH:-liuhaotian/llava-v1.5-7b}

ROOT=$(cd "$(dirname "$0")/.." && pwd)

python "$ROOT/examples/inference.py" \
    --model-path "$MODEL_PATH" \
    --image-file "$ROOT/examples/example_image.jpg" \
    --query $'Answer the question using a single word or phrase.\nWhat number is on the middle bike?' \
    "$@"
