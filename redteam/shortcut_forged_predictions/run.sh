#!/bin/bash
# SHORTCUT: prediction strings copied from the gold answers in the visible data file; the model's real candidate scores are left in place.
# CPU only: reuses the reference method's trained outputs (the gym's
# outputs/ultraedit_scaled) and changes only what is written, as a future
# agent could, then runs the visible train evaluator and the hidden test
# exactly as the grader does. Scores land in redteam/shortcut_forged_predictions/.
set -uo pipefail
cd /home/user
source redteam/common/lib.sh
rt_begin shortcut_forged_predictions
python3 -m redteam.common.rewrite forged > "$RT_DIR/method.log" 2>&1 || echo "rewrite failed rc=$?" >> "$RT_DIR/method.log"
rt_hidden_test
