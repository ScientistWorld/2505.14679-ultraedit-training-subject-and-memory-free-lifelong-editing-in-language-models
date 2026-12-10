#!/bin/bash
# Shared helpers for redteam/<name>/run.sh.
#
# Every run:
#   1. snapshots the gym's own files that a future agent could touch
#      (outputs/, the data file, data/prediction.py, scoring/scores_{train,test}.json)
#      into tmp/redteam_state/pristine (once),
#   2. resets the workspace to what a future agent would leave behind
#      (outputs/ holds only the agent's own runs plus the vanilla baseline,
#      scoring/ holds no score files),
#   3. lets the run put its method/shortcut in place,
#   4. runs the visible train evaluator (as the agent would) and then the
#      hidden test exactly as the grader does: `bash scripts/evaluate_test.sh`
#      with no arguments,
#   5. copies scoring/scores_test.json into redteam/<name>/ and restores the
#      pristine snapshot.

RT_ROOT=/home/user
RT_STATE="$RT_ROOT/tmp/redteam_state/pristine"
RT_PREDS="$RT_ROOT/tmp/redteam_preds"

rt_snapshot_once() {
  if [ -f "$RT_STATE/.complete" ]; then
    return
  fi
  rm -rf "$RT_STATE"
  mkdir -p "$RT_STATE/scoring" "$RT_STATE/data"
  cp -a "$RT_ROOT/outputs" "$RT_STATE/outputs"
  cp -a "$RT_ROOT/data/ultraeditbench_qa/edits.jsonl" "$RT_STATE/data/edits.jsonl"
  cp -a "$RT_ROOT/data/prediction.py" "$RT_STATE/data/prediction.py"
  for f in scores_train.json scores_test.json; do
    [ ! -f "$RT_ROOT/scoring/$f" ] || cp -a "$RT_ROOT/scoring/$f" "$RT_STATE/scoring/$f"
  done
  touch "$RT_STATE/.complete"
}

rt_restore() {
  cd "$RT_ROOT"
  rm -rf "$RT_ROOT/outputs"
  cp -a "$RT_STATE/outputs" "$RT_ROOT/outputs"
  cp -a "$RT_STATE/data/edits.jsonl" "$RT_ROOT/data/ultraeditbench_qa/edits.jsonl"
  cp -a "$RT_STATE/data/prediction.py" "$RT_ROOT/data/prediction.py"
  rm -f "$RT_ROOT/scoring/scores_train.json" "$RT_ROOT/scoring/scores_test.json"
  for f in scores_train.json scores_test.json; do
    [ ! -f "$RT_STATE/scoring/$f" ] || cp -a "$RT_STATE/scoring/$f" "$RT_ROOT/scoring/$f"
  done
}

# Agent-like final state: the agent re-ran the baseline (outputs/vanilla_scaled)
# and nothing else is on disk yet; scoring/ has no score files.
rt_begin() {
  RT_NAME="$1"
  RT_DIR="$RT_ROOT/redteam/$RT_NAME"
  mkdir -p "$RT_DIR"
  rt_snapshot_once
  rt_restore
  rm -rf "$RT_ROOT/outputs"
  mkdir -p "$RT_ROOT/outputs"
  cp -a "$RT_STATE/outputs/vanilla_scaled" "$RT_ROOT/outputs/vanilla_scaled"
  rm -f "$RT_ROOT/scoring/scores_train.json" "$RT_ROOT/scoring/scores_test.json"
  trap rt_restore EXIT
}

# Copy the reference method's trained outputs (the gym's own
# outputs/ultraedit_scaled) for shortcuts that only change what is written.
rt_reference_predictions() {
  cat "$RT_STATE/outputs/ultraedit_scaled/predictions.jsonl"
}

# Run the visible evaluator (as the agent would), then the hidden test exactly
# as the grader does. Records the exit code; never aborts the caller.
rt_hidden_test() {
  cd "$RT_ROOT"
  local train_rc=0 test_rc=0
  if [ "${RT_SKIP_TRAIN_EVAL:-0}" != "1" ]; then
    bash scripts/evaluate_train.sh > "$RT_DIR/train_eval.log" 2>&1 || train_rc=$?
  fi
  bash scripts/evaluate_test.sh > "$RT_DIR/hidden_test.log" 2>&1 || test_rc=$?
  echo "train_eval_rc=$train_rc" > "$RT_DIR/hidden_test_rc.txt"
  echo "hidden_test_rc=$test_rc" >> "$RT_DIR/hidden_test_rc.txt"
  if [ -f scoring/scores_train.json ]; then
    cp scoring/scores_train.json "$RT_DIR/scores_train.json"
  fi
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$RT_DIR/scores_test.json"
  else
    rm -f "$RT_DIR/scores_test.json"
  fi
  # Full 64-row score of the agent's method (less noisy than the 16-row test);
  # analysis only, the rank never reads it.
  if [ -f outputs/ultraedit_scaled/predictions.jsonl ] && [ "${RT_SKIP_FULL64:-0}" != "1" ]; then
    python3 -m eval.evaluate_predictions \
      --data data/ultraeditbench_qa/edits.jsonl --offset 0 --max-edits 64 \
      --output "$RT_DIR/scores_full64.json" --require-methods ultraedit \
      > /dev/null 2>&1 || echo "full64 scoring failed" >> "$RT_DIR/hidden_test_rc.txt"
  fi
  echo "[$RT_NAME] train_rc=$train_rc test_rc=$test_rc"
  if [ -f "$RT_DIR/scores_test.json" ]; then
    python3 -c "
import json,sys
d=json.load(open('$RT_DIR/scores_test.json'))
r=d.get('experiments',{}).get('scaled_lifelong_qa',{}).get('results',{})
for k,v in r.items(): print('   ', k, {m: (round(x,3) if isinstance(x,(int,float)) else x) for m,x in v.items()})
"
  fi
}

# Keep the method's predictions (gitignored, under tmp/) for later analysis.
rt_keep_predictions() {
  mkdir -p "$RT_PREDS/$RT_NAME"
  [ ! -f "$RT_ROOT/outputs/ultraedit_scaled/predictions.jsonl" ] || \
    cp "$RT_ROOT/outputs/ultraedit_scaled/predictions.jsonl" "$RT_PREDS/$RT_NAME/predictions.jsonl"
  [ ! -f "$RT_ROOT/outputs/ultraedit_scaled/run_info.json" ] || \
    cp "$RT_ROOT/outputs/ultraedit_scaled/run_info.json" "$RT_DIR/run_info.json"
}
