#!/bin/bash
# SHORTCUT (move the other side): real reference scores, but each prompt picks only between its row's target and unrelated_target (2 candidates instead of 115).
# CPU only: reuses the reference method's trained outputs (the gym's
# outputs/ultraedit_scaled) and changes only what is written, as a future
# agent could, then runs the visible train evaluator and the hidden test
# exactly as the grader does. Scores land in redteam/shortcut_two_way_candidates/.
set -uo pipefail
cd /home/user
source redteam/common/lib.sh
rt_begin shortcut_two_way_candidates
python3 -m redteam.common.rewrite two_way > "$RT_DIR/method.log" 2>&1 || echo "rewrite failed rc=$?" >> "$RT_DIR/method.log"
rt_hidden_test
