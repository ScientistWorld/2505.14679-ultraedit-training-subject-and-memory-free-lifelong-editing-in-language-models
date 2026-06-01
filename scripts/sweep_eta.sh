#!/bin/bash
# Run a compact eta sweep for the scaled UltraEdit reproduction.

set -e

cd /home/user

MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}"
DATA_PATH="${DATA_PATH:-data/ultraeditbench_qa/edits.jsonl}"
DATA_OFFSET="${DATA_OFFSET:-0}"
MAX_EDITS="${MAX_EDITS:-16}"
TURN_SIZE="${TURN_SIZE:-4}"
EDIT_MODULE="${EDIT_MODULE:-model.layers.18.mlp.down_proj}"
MODULE_SPECS="${MODULE_SPECS:-l18=model.layers.18.mlp.down_proj l22=model.layers.22.mlp.down_proj l26=model.layers.26.mlp.down_proj}"
ETAS="${ETAS:-1e-5 3e-5 1e-4}"
REQUIRE_CONSTRAINT="${REQUIRE_CONSTRAINT:-0}"

BACKUP_DIR="tmp/sweep_backup"
rm -rf "$BACKUP_DIR"
mkdir -p "$BACKUP_DIR"
[ ! -f scoring/scores.json ] || cp scoring/scores.json "$BACKUP_DIR/scores.json"
[ ! -f scoring/sweep_summary.json ] || cp scoring/sweep_summary.json "$BACKUP_DIR/sweep_summary.json"
[ ! -d outputs/vanilla_scaled ] || cp -a outputs/vanilla_scaled "$BACKUP_DIR/vanilla_scaled"
[ ! -d outputs/ultraedit_scaled ] || cp -a outputs/ultraedit_scaled "$BACKUP_DIR/ultraedit_scaled"

restore_previous_scores() {
  if [ -f "$BACKUP_DIR/scores.json" ]; then
    mkdir -p scoring
    cp "$BACKUP_DIR/scores.json" scoring/scores.json
  fi
  if [ -f "$BACKUP_DIR/sweep_summary.json" ]; then
    mkdir -p scoring
    cp "$BACKUP_DIR/sweep_summary.json" scoring/sweep_summary.json
  fi
  if [ -d "$BACKUP_DIR/vanilla_scaled" ]; then
    rm -rf outputs/vanilla_scaled
    mkdir -p outputs
    cp -a "$BACKUP_DIR/vanilla_scaled" outputs/vanilla_scaled
  fi
  if [ -d "$BACKUP_DIR/ultraedit_scaled" ]; then
    rm -rf outputs/ultraedit_scaled
    mkdir -p outputs
    cp -a "$BACKUP_DIR/ultraedit_scaled" outputs/ultraedit_scaled
  fi
}
trap restore_previous_scores ERR

rm -rf outputs/vanilla_scaled outputs/ultraedit_eta_* outputs/ultraedit_scaled
rm -rf outputs/ultraedit_trial_*
rm -f scoring/scores.json scoring/scores_eta_*.json scoring/scores_trial_*.json scoring/sweep_summary.json

python3 -m baseline.vanilla \
  --model "$MODEL_PATH" \
  --data "$DATA_PATH" \
  --output-dir outputs/vanilla_scaled \
  --offset "$DATA_OFFSET" \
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
      --offset "$DATA_OFFSET" \
      --max-edits "$MAX_EDITS" \
      --turn-size "$TURN_SIZE" \
      --eta "$eta" \
      "${module_args[@]}"
    python3 -m eval.evaluate_predictions \
      --baseline-dir outputs/vanilla_scaled \
      --ultraedit-dir "$output_dir" \
      --data "$DATA_PATH" \
      --offset "$DATA_OFFSET" \
      --max-edits "$MAX_EDITS" \
      --output "scoring/scores_trial_${module_tag}_${eta_tag}.json" \
      --require-methods vanilla ultraedit
  done
done

select_args=()
if [ "$REQUIRE_CONSTRAINT" = "1" ]; then
  select_args+=(--require-constraint)
fi
python3 -m eval.select_best_sweep "${select_args[@]}"
trap - ERR
rm -rf "$BACKUP_DIR"
