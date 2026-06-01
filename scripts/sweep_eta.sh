#!/bin/bash
# Run a compact eta sweep for the scaled UltraEdit reproduction.

set -e

cd /home/user

MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}"
DATA_PATH="${DATA_PATH:-data/ultraeditbench_qa/edits.jsonl}"
MAX_EDITS="${MAX_EDITS:-16}"
TURN_SIZE="${TURN_SIZE:-4}"
EDIT_MODULE="${EDIT_MODULE:-model.layers.18.mlp.down_proj}"
MODULE_SPECS="${MODULE_SPECS:-l18=model.layers.18.mlp.down_proj l22=model.layers.22.mlp.down_proj l26=model.layers.26.mlp.down_proj}"
ETAS="${ETAS:-1e-5 3e-5 1e-4}"

rm -rf outputs/vanilla_scaled outputs/ultraedit_eta_* outputs/ultraedit_scaled
rm -rf outputs/ultraedit_trial_*
rm -f scoring/scores.json scoring/scores_eta_*.json scoring/scores_trial_*.json scoring/sweep_summary.json

python3 -m baseline.vanilla \
  --model "$MODEL_PATH" \
  --data "$DATA_PATH" \
  --output-dir outputs/vanilla_scaled \
  --max-edits "$MAX_EDITS"

for spec in $MODULE_SPECS; do
  module_tag="${spec%%=*}"
  module_csv="${spec#*=}"
  for eta in $ETAS; do
    eta_tag="$(printf '%s' "$eta" | tr '.-' 'pm')"
    output_dir="outputs/ultraedit_trial_${module_tag}_${eta_tag}"
    module_args=()
    IFS=',' read -ra modules <<< "$module_csv"
    for module_name in "${modules[@]}"; do
      module_args+=(--module "$module_name")
    done
    python3 -m method.ultraedit \
      --model "$MODEL_PATH" \
      --data "$DATA_PATH" \
      --output-dir "$output_dir" \
      --max-edits "$MAX_EDITS" \
      --turn-size "$TURN_SIZE" \
      --eta "$eta" \
      "${module_args[@]}"
    python3 -m eval.evaluate_predictions \
      --baseline-dir outputs/vanilla_scaled \
      --ultraedit-dir "$output_dir" \
      --output "scoring/scores_trial_${module_tag}_${eta_tag}.json"
  done
done

python3 -m eval.select_best_sweep
