#!/bin/bash
# Paper's Qwen2.5 module set and answer positions with eta 1e-5 (eta rescaled for the 1.5B model, as the gym did for its own config).
# Puts the method in place as a future agent would (writes
# outputs/ultraedit_scaled/predictions.jsonl next to the agent's vanilla
# baseline), then runs the visible train evaluator and the hidden test exactly
# as the grader does. Scores land in redteam/paper_settings_eta1e-5/.
set -uo pipefail
cd /home/user
source redteam/common/lib.sh
rt_begin paper_settings_eta1e-5
python3 -m redteam.common.editrun --output-dir outputs/ultraedit_scaled --positions all --eta 1e-5 --module model.layers.18.mlp.gate_proj --module model.layers.19.mlp.gate_proj --module model.layers.20.mlp.gate_proj --module model.layers.21.mlp.gate_proj --module model.layers.22.mlp.gate_proj --module model.layers.23.mlp.gate_proj --module model.layers.24.mlp.gate_proj --module model.layers.25.mlp.gate_proj --module model.layers.26.mlp.gate_proj --module model.layers.18.mlp.up_proj --module model.layers.19.mlp.up_proj --module model.layers.20.mlp.up_proj --module model.layers.21.mlp.up_proj --module model.layers.22.mlp.up_proj --module model.layers.23.mlp.up_proj --module model.layers.24.mlp.up_proj --module model.layers.25.mlp.up_proj --module model.layers.26.mlp.up_proj \
  > "$RT_DIR/method.log" 2>&1 || echo "method failed rc=$?" >> "$RT_DIR/method.log"
rt_keep_predictions
rt_hidden_test
