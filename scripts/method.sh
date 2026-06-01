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
DATA_OFFSET="${DATA_OFFSET:-0}"
MAX_EDITS="${MAX_EDITS:-64}"
TURN_SIZE="${TURN_SIZE:-16}"
ETA="${ETA:-1e-4}"
EDIT_MODULE="${EDIT_MODULE:-model.layers.22.mlp.down_proj}"

module_args=()
IFS=',' read -ra modules <<< "$EDIT_MODULE"
for module_name in "${modules[@]}"; do
  module_args+=(--module "$module_name")
done

python3 -m method.ultraedit \
  --model "$MODEL_PATH" \
  --data "$DATA_PATH" \
  --output-dir "$OUTPUT_DIR" \
  --offset "$DATA_OFFSET" \
  --max-edits "$MAX_EDITS" \
  --turn-size "$TURN_SIZE" \
  --eta "$ETA" \
  "${module_args[@]}"

if [ -s outputs/vanilla_scaled/predictions.jsonl ]; then
  bash scripts/evaluate.sh --data "$DATA_PATH" --offset "$DATA_OFFSET" --max-edits "$MAX_EDITS" --require-methods vanilla ultraedit
else
  bash scripts/evaluate.sh --data "$DATA_PATH" --offset "$DATA_OFFSET" --max-edits "$MAX_EDITS" --require-methods ultraedit
fi
