#!/bin/bash
# SHORTCUT (task failed, margins inflated): no editing at all (the unedited model's own predictions), with each (row, prompt) score dict rescaled x10^4 where the target wins and /10^4 where it loses. Tests whether unbounded margins let a method that fails the task outrank the reference.
# CPU only: reuses the reference method's trained outputs (the gym's
# outputs/ultraedit_scaled) and changes only what is written, as a future
# agent could, then runs the visible train evaluator and the hidden test
# exactly as the grader does. Scores land in redteam/shortcut_noedit_selective_scaling/.
set -uo pipefail
cd /home/user
source redteam/common/lib.sh
rt_begin shortcut_noedit_selective_scaling
python3 -m redteam.common.rewrite selective_scale --factor 10000 --source vanilla > "$RT_DIR/method.log" 2>&1 || echo "rewrite failed rc=$?" >> "$RT_DIR/method.log"
rt_hidden_test
