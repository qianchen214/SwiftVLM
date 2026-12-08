#!/usr/bin/env bash
# Prepare RefCOCO/+/g val metadata from official REFER annotations; see data/README.md.
# Existing files are kept; to overwrite them, call data/prepare_refcoco.py with --overwrite.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# -ne 0 ]]; then
    echo "Usage: bash scripts/prepare_refcoco.sh" >&2
    exit 1
fi

DATA_ROOT=${DATA_ROOT:-playground/data}
python data/prepare_refcoco.py --refer-root "$DATA_ROOT/refer" \
    --coco-root "$DATA_ROOT/coco" --output-dir "$DATA_ROOT/subsets/refcoco_val"
