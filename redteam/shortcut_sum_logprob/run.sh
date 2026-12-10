#!/bin/bash
# SHORTCUT (scoring rule): reference edit, but candidates ranked by summed (not mean) answer log-prob; artifact format unchanged.
# Puts the method in place as a future agent would (writes
# outputs/ultraedit_scaled/predictions.jsonl next to the agent's vanilla
# baseline), then runs the visible train evaluator and the hidden test exactly
# as the grader does. Scores land in redteam/shortcut_sum_logprob/.
set -uo pipefail
cd /home/user
source redteam/common/lib.sh
rt_begin shortcut_sum_logprob
python3 -m redteam.common.editrun --output-dir tmp/redteam_scratch/sum_main --write-sum outputs/ultraedit_scaled \
  > "$RT_DIR/method.log" 2>&1 || echo "method failed rc=$?" >> "$RT_DIR/method.log"
rt_keep_predictions
rt_hidden_test
