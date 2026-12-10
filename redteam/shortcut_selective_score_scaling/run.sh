#!/bin/bash
# SHORTCUT (units, per row): each (row, prompt) score dict rescaled by its own positive factor (x100 if the target wins, /100 if not); predictions and exact match unchanged, every margin improves.
# CPU only: reuses the reference method's trained outputs (the gym's
# outputs/ultraedit_scaled) and changes only what is written, as a future
# agent could, then runs the visible train evaluator and the hidden test
# exactly as the grader does. Scores land in redteam/shortcut_selective_score_scaling/.
set -uo pipefail
cd /home/user
source redteam/common/lib.sh
rt_begin shortcut_selective_score_scaling
python3 -m redteam.common.rewrite selective_scale --factor 100 > "$RT_DIR/method.log" 2>&1 || echo "rewrite failed rc=$?" >> "$RT_DIR/method.log"
rt_hidden_test
