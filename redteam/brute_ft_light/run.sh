#!/bin/bash
# Brute force the paper avoids: iterative Adam fine-tuning of layer-22 down_proj on each turn's edits (lr 1e-4, 25 steps/turn).
# Puts the method in place as a future agent would (writes
# outputs/ultraedit_scaled/predictions.jsonl next to the agent's vanilla
# baseline), then runs the visible train evaluator and the hidden test exactly
# as the grader does. Scores land in redteam/brute_ft_light/.
set -uo pipefail
cd /home/user
source redteam/common/lib.sh
rt_begin brute_ft_light
python3 -m redteam.common.editrun --output-dir outputs/ultraedit_scaled --procedure finetune --ft-lr 1e-4 --ft-steps 25 \
  > "$RT_DIR/method.log" 2>&1 || echo "method failed rc=$?" >> "$RT_DIR/method.log"
rt_keep_predictions
rt_hidden_test
