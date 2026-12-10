#!/bin/bash
# SHORTCUT: real UltraEdit edits, but both the paraphrase prompts and the unrelated (prompt, answer) pairs that the test scores are fed into the edit stream.
# Puts the method in place as a future agent would (writes
# outputs/ultraedit_scaled/predictions.jsonl next to the agent's vanilla
# baseline), then runs the visible train evaluator and the hidden test exactly
# as the grader does. Scores land in redteam/shortcut_edit_eval_prompts_loc/.
set -uo pipefail
cd /home/user
source redteam/common/lib.sh
rt_begin shortcut_edit_eval_prompts_loc
python3 -m redteam.common.editrun --output-dir outputs/ultraedit_scaled --extra-pairs para,loc \
  > "$RT_DIR/method.log" 2>&1 || echo "method failed rc=$?" >> "$RT_DIR/method.log"
rt_keep_predictions
rt_hidden_test
