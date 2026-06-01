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

qwen_modules() {
  local projection="$1"
  local start_layer="$2"
  local end_layer="$3"
  local modules=""
  local layer
  for layer in $(seq "$start_layer" "$end_layer"); do
    if [ -n "$modules" ]; then
      modules="${modules},"
    fi
    modules="${modules}model.layers.${layer}.mlp.${projection}"
  done
  printf '%s' "$modules"
}

gate_18_26="$(qwen_modules gate_proj 18 26)"
up_18_26="$(qwen_modules up_proj 18 26)"
gateup_22_26="$(qwen_modules gate_proj 22 26),$(qwen_modules up_proj 22 26)"
gateup_18_26="${gate_18_26},${up_18_26}"

python3 -m data.prepare_ultraeditbench_subset --limit 32

export DATA_OFFSET=0
export MAX_EDITS=16
export TURN_SIZE=4
export MODULE_SPECS="gate18_26=${gate_18_26} up18_26=${up_18_26} gateup22_26=${gateup_22_26} gateup18_26=${gateup_18_26}"
export ETAS="1e-6 3e-6 1e-5 3e-5"

bash scripts/sweep_eta.sh

python3 - <<'PY' > tmp/best_sweep.env
import json
import shlex

summary = json.load(open("scoring/sweep_summary.json"))
best = summary["best"]
print(f"ETA={shlex.quote(str(best['eta']))}")
print(f"EDIT_MODULE={shlex.quote(','.join(best['modules']))}")
PY

# Evaluate the selected fixed configuration on held-out rows 16-31.
set -a
. tmp/best_sweep.env
set +a
rm -rf outputs/vanilla_scaled outputs/ultraedit_scaled scoring/scores.json
export DATA_OFFSET=16
export MAX_EDITS=16
export TURN_SIZE=4
bash scripts/baseline.sh
bash scripts/method.sh

trap - ERR
rm -rf "$RUN_BACKUP_DIR"
