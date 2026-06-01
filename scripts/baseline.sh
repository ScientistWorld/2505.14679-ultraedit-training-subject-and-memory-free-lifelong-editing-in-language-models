#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/vanilla_scaled}"
DATA_PATH="${DATA_PATH:-data/ultraeditbench_qa/edits.jsonl}"
DATA_OFFSET="${DATA_OFFSET:-0}"
MAX_EDITS="${MAX_EDITS:-64}"
SCORES_OUTPUT="${SCORES_OUTPUT:-scoring/scores_baseline.json}"

python3 -m baseline.vanilla \
  --model "$MODEL_PATH" \
  --data "$DATA_PATH" \
  --output-dir "$OUTPUT_DIR" \
  --offset "$DATA_OFFSET" \
  --max-edits "$MAX_EDITS"

bash scripts/evaluate.sh \
  --data "$DATA_PATH" \
  --offset "$DATA_OFFSET" \
  --max-edits "$MAX_EDITS" \
  --output "$SCORES_OUTPUT" \
  --require-methods vanilla
