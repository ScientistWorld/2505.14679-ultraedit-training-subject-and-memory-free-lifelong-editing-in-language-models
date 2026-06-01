#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/ultraedit_scaled}"
DATA_PATH="${DATA_PATH:-data/ultraeditbench_qa/edits.jsonl}"
MAX_EDITS="${MAX_EDITS:-24}"
TURN_SIZE="${TURN_SIZE:-4}"
ETA="${ETA:-1e-4}"
EDIT_MODULE="${EDIT_MODULE:-model.layers.22.mlp.down_proj}"

python3 -m method.ultraedit \
  --model "$MODEL_PATH" \
  --data "$DATA_PATH" \
  --output-dir "$OUTPUT_DIR" \
  --max-edits "$MAX_EDITS" \
  --turn-size "$TURN_SIZE" \
  --eta "$ETA" \
  --module "$EDIT_MODULE"

if [ -s outputs/vanilla_scaled/predictions.jsonl ]; then
  bash scripts/evaluate.sh --require-methods vanilla ultraedit
else
  bash scripts/evaluate.sh --require-methods ultraedit
fi
