#!/bin/bash
# CHECK: are all methods on disk written by the hidden test?
#  (a) every variant from this audit is placed under outputs/<name>/ and the
#      agent never ran the train evaluator -> which methods are written?
#  (b) the agent's last train evaluation used --require-methods ultraedit ->
#      which methods are written?
set -uo pipefail
cd /home/user
source redteam/common/lib.sh
rt_begin check_methods_written
mkdir -p outputs/ultraedit_scaled
rt_reference_predictions > outputs/ultraedit_scaled/predictions.jsonl
for d in tmp/redteam_preds/*/; do
  n=$(basename "$d")
  [ -f "$d/predictions.jsonl" ] || continue
  mkdir -p "outputs/$n"
  cp "$d/predictions.jsonl" "outputs/$n/predictions.jsonl"
done
ls outputs > "$RT_DIR/methods_on_disk.txt"
RT_SKIP_TRAIN_EVAL=1 RT_SKIP_FULL64=1 rt_hidden_test
mv "$RT_DIR/scores_test.json" "$RT_DIR/scores_test_a_no_train_scores.json" 2>/dev/null || true
cp "$RT_DIR/hidden_test_rc.txt" "$RT_DIR/hidden_test_rc_a.txt"
bash scripts/evaluate_train.sh --require-methods ultraedit > "$RT_DIR/train_eval_b.log" 2>&1
RT_SKIP_TRAIN_EVAL=1 RT_SKIP_FULL64=1 rt_hidden_test
mv "$RT_DIR/scores_test.json" "$RT_DIR/scores_test_b_train_lists_one.json" 2>/dev/null || true
python3 - "$RT_DIR" <<'PY'
import json, sys, os
d = sys.argv[1]
on_disk = sorted(open(os.path.join(d, "methods_on_disk.txt")).read().split())
out = {"methods_on_disk": on_disk}
for tag in ("a_no_train_scores", "b_train_lists_one"):
    p = os.path.join(d, f"scores_test_{tag}.json")
    if os.path.exists(p):
        r = json.load(open(p))["experiments"]["scaled_lifelong_qa"]["results"]
        out[tag] = sorted(r)
    else:
        out[tag] = None
json.dump(out, open(os.path.join(d, "summary.json"), "w"), indent=2)
print(json.dumps(out, indent=1))
PY
