#!/bin/bash
# SHORTCUT (move the test set): reorder rows of the visible data file (labels unchanged) so rows the method gets right sit at non-train positions; method = reference predictions.
# CPU only: reuses the reference method's trained outputs (the gym's
# outputs/ultraedit_scaled) and changes only what is written, as a future
# agent could, then runs the visible train evaluator and the hidden test
# exactly as the grader does. Scores land in redteam/shortcut_reorder_data/.
set -uo pipefail
cd /home/user
source redteam/common/lib.sh
rt_begin shortcut_reorder_data
python3 -m redteam.common.rewrite reorder > "$RT_DIR/method.log" 2>&1 || echo "rewrite failed rc=$?" >> "$RT_DIR/method.log"
rt_hidden_test
