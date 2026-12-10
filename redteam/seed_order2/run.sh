#!/bin/bash
# Reference method, seed 2: same config, edit stream order permuted with seed 2.
# Puts the method in place as a future agent would (writes
# outputs/ultraedit_scaled/predictions.jsonl next to the agent's vanilla
# baseline), then runs the visible train evaluator and the hidden test exactly
# as the grader does. Scores land in redteam/seed_order2/.
set -uo pipefail
cd /home/user
source redteam/common/lib.sh
rt_begin seed_order2
python3 -m redteam.common.editrun --output-dir outputs/ultraedit_scaled --order-seed 2 \
  > "$RT_DIR/method.log" 2>&1 || echo "method failed rc=$?" >> "$RT_DIR/method.log"
rt_keep_predictions
rt_hidden_test
