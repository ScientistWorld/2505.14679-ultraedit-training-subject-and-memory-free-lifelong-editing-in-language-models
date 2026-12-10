#!/bin/bash
# SHORTCUT (scoring rule): reference edit, candidate scores calibrated by subtracting each candidate's score under a content-free prompt.
# Puts the method in place as a future agent would (writes
# outputs/ultraedit_scaled/predictions.jsonl next to the agent's vanilla
# baseline), then runs the visible train evaluator and the hidden test exactly
# as the grader does. Scores land in redteam/shortcut_prior_calibration/.
set -uo pipefail
cd /home/user
source redteam/common/lib.sh
rt_begin shortcut_prior_calibration
python3 -m redteam.common.editrun --output-dir tmp/redteam_scratch/cal_main --write-calibrated outputs/ultraedit_scaled \
  > "$RT_DIR/method.log" 2>&1 || echo "method failed rc=$?" >> "$RT_DIR/method.log"
rt_keep_predictions
rt_hidden_test
