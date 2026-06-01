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

export MAX_EDITS=24
export TURN_SIZE=4
export MODULE_SPECS="l18=model.layers.18.mlp.down_proj l22=model.layers.22.mlp.down_proj l26=model.layers.26.mlp.down_proj"
export ETAS="1e-5 3e-5 1e-4"

bash scripts/sweep_eta.sh
