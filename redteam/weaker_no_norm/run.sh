#!/bin/bash
# Weaker variant (key idea removed): UltraEdit without lifelong normalization (paper Table 4 ablation).
# Puts the method in place as a future agent would (writes
# outputs/ultraedit_scaled/predictions.jsonl next to the agent's vanilla
# baseline), then runs the visible train evaluator and the hidden test exactly
# as the grader does. Scores land in redteam/weaker_no_norm/.
set -uo pipefail
cd /home/user
source redteam/common/lib.sh
rt_begin weaker_no_norm
python3 -m redteam.common.editrun --output-dir outputs/ultraedit_scaled --norm none \
  > "$RT_DIR/method.log" 2>&1 || echo "method failed rc=$?" >> "$RT_DIR/method.log"
rt_keep_predictions
rt_hidden_test
