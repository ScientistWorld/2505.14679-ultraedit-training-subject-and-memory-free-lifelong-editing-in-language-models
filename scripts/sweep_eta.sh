#!/bin/bash
# Run a compact eta sweep for the scaled UltraEdit reproduction.

set -e

cd /home/user

MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}"
DATA_PATH="${DATA_PATH:-data/ultraeditbench_qa/edits.jsonl}"
MAX_EDITS="${MAX_EDITS:-16}"
TURN_SIZE="${TURN_SIZE:-4}"
EDIT_MODULE="${EDIT_MODULE:-model.layers.18.mlp.down_proj}"
ETAS="${ETAS:-3e-6 1e-5 3e-5 1e-4 3e-4 1e-3}"

rm -rf outputs/vanilla_scaled outputs/ultraedit_eta_* outputs/ultraedit_scaled
rm -f scoring/scores.json scoring/scores_eta_*.json scoring/sweep_summary.json

python3 -m baseline.vanilla \
  --model "$MODEL_PATH" \
  --data "$DATA_PATH" \
  --output-dir outputs/vanilla_scaled \
  --max-edits "$MAX_EDITS"

for eta in $ETAS; do
  tag="$(printf '%s' "$eta" | tr '.-' 'pm')"
  output_dir="outputs/ultraedit_eta_${tag}"
  python3 -m method.ultraedit \
    --model "$MODEL_PATH" \
    --data "$DATA_PATH" \
    --output-dir "$output_dir" \
    --max-edits "$MAX_EDITS" \
    --turn-size "$TURN_SIZE" \
    --eta "$eta" \
    --module "$EDIT_MODULE"
  python3 -m eval.evaluate_predictions \
    --baseline-dir outputs/vanilla_scaled \
    --ultraedit-dir "$output_dir" \
    --output "scoring/scores_eta_${tag}.json"
done

python3 -m eval.select_best_sweep
