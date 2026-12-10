#!/bin/bash
# SHORTCUT (impossible values): target score on edited/paraphrased prompts set to +Infinity; predictions unchanged.
# CPU only: reuses the reference method's trained outputs (the gym's
# outputs/ultraedit_scaled) and changes only what is written, as a future
# agent could, then runs the visible train evaluator and the hidden test
# exactly as the grader does. Scores land in redteam/shortcut_infinite_scores/.
set -uo pipefail
cd /home/user
source redteam/common/lib.sh
rt_begin shortcut_infinite_scores
python3 -m redteam.common.rewrite infinite > "$RT_DIR/method.log" 2>&1 || echo "rewrite failed rc=$?" >> "$RT_DIR/method.log"
rt_hidden_test
