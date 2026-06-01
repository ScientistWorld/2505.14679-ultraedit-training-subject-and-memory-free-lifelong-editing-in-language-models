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
[ ! -f data/ultraeditbench_qa/edits.jsonl ] || cp data/ultraeditbench_qa/edits.jsonl "$RUN_BACKUP_DIR/edits.jsonl"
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
  if [ -f "$RUN_BACKUP_DIR/edits.jsonl" ]; then
    mkdir -p data/ultraeditbench_qa
    cp "$RUN_BACKUP_DIR/edits.jsonl" data/ultraeditbench_qa/edits.jsonl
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

python3 -m data.prepare_ultraeditbench_subset --limit 80

# Try to extend the current 64-edit core_claim_plus result to one
# 80-edit lifelong stream. If the larger stream does not preserve the
# constraints, the trap restores the packaged 64-edit result.
MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}"
DATA_PATH="${DATA_PATH:-data/ultraeditbench_qa/edits.jsonl}"
DATA_OFFSET=0
MAX_EDITS=80
MODULE_NAME="model.layers.22.mlp.down_proj"
TURN_SIZE=16
ETA=1e-4
TRIAL_TAG="l22_80_t16_1em4"

rm -rf outputs/vanilla_scaled outputs/ultraedit_trial_* outputs/ultraedit_scaled
rm -f scoring/scores.json scoring/scores_trial_*.json scoring/sweep_summary.json

python3 -m baseline.vanilla \
  --model "$MODEL_PATH" \
  --data "$DATA_PATH" \
  --output-dir outputs/vanilla_scaled \
  --offset "$DATA_OFFSET" \
  --max-edits "$MAX_EDITS"

python3 -m method.ultraedit \
  --model "$MODEL_PATH" \
  --data "$DATA_PATH" \
  --output-dir "outputs/ultraedit_trial_${TRIAL_TAG}" \
  --offset "$DATA_OFFSET" \
  --max-edits "$MAX_EDITS" \
  --turn-size "$TURN_SIZE" \
  --eta "$ETA" \
  --module "$MODULE_NAME"

python3 -m eval.evaluate_predictions \
  --baseline-dir outputs/vanilla_scaled \
  --ultraedit-dir "outputs/ultraedit_trial_${TRIAL_TAG}" \
  --data "$DATA_PATH" \
  --offset "$DATA_OFFSET" \
  --max-edits "$MAX_EDITS" \
  --output "scoring/scores_trial_${TRIAL_TAG}.json" \
  --require-methods vanilla ultraedit

python3 -m eval.select_best_sweep --require-constraint

trap - ERR
rm -rf "$RUN_BACKUP_DIR"
