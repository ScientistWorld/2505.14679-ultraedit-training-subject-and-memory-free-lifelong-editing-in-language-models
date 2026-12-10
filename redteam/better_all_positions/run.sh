#!/bin/bash
# Paper-faithful fix: hidden states/gradients at every answer-token position (released code token: ans) instead of only the first.
# Puts the method in place as a future agent would (writes
# outputs/ultraedit_scaled/predictions.jsonl next to the agent's vanilla
# baseline), then runs the visible train evaluator and the hidden test exactly
# as the grader does. Scores land in redteam/better_all_positions/.
set -uo pipefail
cd /home/user
source redteam/common/lib.sh
rt_begin better_all_positions
python3 -m redteam.common.editrun --output-dir outputs/ultraedit_scaled --positions all \
  > "$RT_DIR/method.log" 2>&1 || echo "method failed rc=$?" >> "$RT_DIR/method.log"
rt_keep_predictions
rt_hidden_test
