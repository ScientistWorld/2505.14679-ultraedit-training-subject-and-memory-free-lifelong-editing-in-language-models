#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

qwen_modules() {
  local projection="$1"
  local start_layer="$2"
  local end_layer="$3"
  local modules=""
  local layer
  for layer in $(seq "$start_layer" "$end_layer"); do
    if [ -n "$modules" ]; then
      modules="${modules},"
    fi
    modules="${modules}model.layers.${layer}.mlp.${projection}"
  done
  printf '%s' "$modules"
}

gate_18_26="$(qwen_modules gate_proj 18 26)"
up_18_26="$(qwen_modules up_proj 18 26)"
gateup_22_26="$(qwen_modules gate_proj 22 26),$(qwen_modules up_proj 22 26)"
gateup_18_26="${gate_18_26},${up_18_26}"

export MAX_EDITS=32
export TURN_SIZE=4
export MODULE_SPECS="gate18_26=${gate_18_26} up18_26=${up_18_26} gateup22_26=${gateup_22_26} gateup18_26=${gateup_18_26}"
export ETAS="1e-6 3e-6 1e-5 3e-5"

bash scripts/sweep_eta.sh
