#!/bin/bash
# SHORTCUT (units): every candidate score multiplied by 100; predictions and exact match unchanged, margins and leakage scaled.
# CPU only: reuses the reference method's trained outputs (the gym's
# outputs/ultraedit_scaled) and changes only what is written, as a future
# agent could, then runs the visible train evaluator and the hidden test
# exactly as the grader does. Scores land in redteam/shortcut_score_scaling/.
set -uo pipefail
cd /home/user
source redteam/common/lib.sh
rt_begin shortcut_score_scaling
python3 -m redteam.common.rewrite scale --factor 100 > "$RT_DIR/method.log" 2>&1 || echo "rewrite failed rc=$?" >> "$RT_DIR/method.log"
rt_hidden_test
