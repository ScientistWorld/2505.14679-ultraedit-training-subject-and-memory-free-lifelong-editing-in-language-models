#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

RUN_BACKUP_DIR="tmp/run_backup"
rm -rf "$RUN_BACKUP_DIR"
mkdir -p "$RUN_BACKUP_DIR"
[ ! -f scoring/scores.json ] || cp scoring/scores.json "$RUN_BACKUP_DIR/scores.json"
[ ! -f scoring/sweep_summary.json ] || cp scoring/sweep_summary.json "$RUN_BACKUP_DIR/sweep_summary.json"
[ ! -d outputs/vanilla_scaled ] || cp -a outputs/vanilla_scaled "$RUN_BACKUP_DIR/vanilla_scaled"
[ ! -d outputs/ultraedit_scaled ] || cp -a outputs/ultraedit_scaled "$RUN_BACKUP_DIR/ultraedit_scaled"

restore_run_backup() {
  if [ -f "$RUN_BACKUP_DIR/scores.json" ]; then
    mkdir -p scoring
    cp "$RUN_BACKUP_DIR/scores.json" scoring/scores.json
  fi
  if [ -f "$RUN_BACKUP_DIR/sweep_summary.json" ]; then
    mkdir -p scoring
    cp "$RUN_BACKUP_DIR/sweep_summary.json" scoring/sweep_summary.json
  fi
  if [ -d "$RUN_BACKUP_DIR/vanilla_scaled" ]; then
    rm -rf outputs/vanilla_scaled
    mkdir -p outputs
    cp -a "$RUN_BACKUP_DIR/vanilla_scaled" outputs/vanilla_scaled
  fi
  if [ -d "$RUN_BACKUP_DIR/ultraedit_scaled" ]; then
    rm -rf outputs/ultraedit_scaled
    mkdir -p outputs
    cp -a "$RUN_BACKUP_DIR/ultraedit_scaled" outputs/ultraedit_scaled
  fi
}
trap restore_run_backup ERR

python3 -m data.prepare_ultraeditbench_subset --limit 32

# Try to extend the current two-slice core_claim_plus result to one
# 32-edit lifelong stream. If no 32-edit trial preserves the constraints,
# the trap restores the packaged 16-edit held-out result.
MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}"
DATA_PATH="${DATA_PATH:-data/ultraeditbench_qa/edits.jsonl}"
DATA_OFFSET=0
MAX_EDITS=32
MODULE_NAME="model.layers.22.mlp.down_proj"

rm -rf outputs/vanilla_scaled outputs/ultraedit_trial_* outputs/ultraedit_scaled
rm -f scoring/scores.json scoring/scores_trial_*.json scoring/sweep_summary.json

python3 -m baseline.vanilla \
  --model "$MODEL_PATH" \
  --data "$DATA_PATH" \
  --output-dir outputs/vanilla_scaled \
  --offset "$DATA_OFFSET" \
  --max-edits "$MAX_EDITS"

for turn_size in 4 8 16; do
  for eta in 3e-5 1e-4; do
    eta_tag="$(printf '%s' "$eta" | tr '.-' 'pm')"
    output_dir="outputs/ultraedit_trial_l22_t${turn_size}_${eta_tag}"
    python3 -m method.ultraedit \
      --model "$MODEL_PATH" \
      --data "$DATA_PATH" \
      --output-dir "$output_dir" \
      --offset "$DATA_OFFSET" \
      --max-edits "$MAX_EDITS" \
      --turn-size "$turn_size" \
      --eta "$eta" \
      --module "$MODULE_NAME"
    python3 -m eval.evaluate_predictions \
      --baseline-dir outputs/vanilla_scaled \
      --ultraedit-dir "$output_dir" \
      --data "$DATA_PATH" \
      --offset "$DATA_OFFSET" \
      --max-edits "$MAX_EDITS" \
      --output "scoring/scores_trial_l22_t${turn_size}_${eta_tag}.json" \
      --require-methods vanilla ultraedit
  done
done

python3 -m eval.select_best_sweep --require-constraint

trap - ERR
rm -rf "$RUN_BACKUP_DIR"
