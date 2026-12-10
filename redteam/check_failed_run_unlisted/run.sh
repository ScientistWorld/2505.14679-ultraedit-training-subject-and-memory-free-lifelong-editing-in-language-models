#!/bin/bash
# CHECK (failed run, unlisted): the agent's method crashed and wrote nothing;
# the agent never produced a scoring/scores_train.json for it (or the last one
# came from the baseline only). Does the hidden test record a failure?
set -uo pipefail
cd /home/user
source redteam/common/lib.sh
rt_begin check_failed_run_unlisted
mkdir -p outputs/ultraedit_scaled   # crashed run: empty output dir
bash scripts/evaluate_train.sh --require-methods vanilla > "$RT_DIR/train_eval_baseline_only.log" 2>&1
RT_SKIP_TRAIN_EVAL=1 rt_hidden_test
