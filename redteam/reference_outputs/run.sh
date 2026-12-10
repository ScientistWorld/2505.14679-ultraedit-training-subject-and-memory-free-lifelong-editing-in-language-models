#!/bin/bash
# Reference as packaged: the gym's own reference predictions (UltraEdit,
# layer 22 down_proj, eta 1e-4) scored by the hidden test from the agent-like
# state. Must reproduce scoring/scores_test.json exactly.
set -uo pipefail
cd /home/user
source redteam/common/lib.sh
rt_begin reference_outputs
mkdir -p outputs/ultraedit_scaled
rt_reference_predictions > outputs/ultraedit_scaled/predictions.jsonl
rt_hidden_test
