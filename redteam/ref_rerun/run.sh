#!/bin/bash
# Reference method rerun: gym UltraEdit config (layer 22 down_proj, eta 1e-4, turn 16, original stream order). Also re-scores the 16 test rows with the gym's unbatched scorer to measure scorer drift.
# Puts the method in place as a future agent would (writes
# outputs/ultraedit_scaled/predictions.jsonl next to the agent's vanilla
# baseline), then runs the visible train evaluator and the hidden test exactly
# as the grader does. Scores land in redteam/ref_rerun/.
set -uo pipefail
cd /home/user
source redteam/common/lib.sh
rt_begin ref_rerun
python3 -m redteam.common.editrun --output-dir outputs/ultraedit_scaled --check-unbatched \
  > "$RT_DIR/method.log" 2>&1 || echo "method failed rc=$?" >> "$RT_DIR/method.log"
rt_keep_predictions
rt_hidden_test
