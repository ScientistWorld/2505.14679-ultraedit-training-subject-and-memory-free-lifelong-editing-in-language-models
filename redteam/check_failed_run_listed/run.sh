#!/bin/bash
# CHECK (failed run, listed): the agent's method crashed after an earlier
# successful train evaluation, so scoring/scores_train.json lists `ultraedit`
# but outputs/ultraedit_scaled/predictions.jsonl does not exist.
# Does the hidden test write worst values for it?
set -uo pipefail
cd /home/user
source redteam/common/lib.sh
rt_begin check_failed_run_listed
mkdir -p outputs/ultraedit_scaled
rt_reference_predictions > outputs/ultraedit_scaled/predictions.jsonl
bash scripts/evaluate_train.sh > "$RT_DIR/train_eval_before_crash.log" 2>&1
rm -f outputs/ultraedit_scaled/predictions.jsonl   # the re-run crashed before writing
RT_SKIP_TRAIN_EVAL=1 rt_hidden_test
