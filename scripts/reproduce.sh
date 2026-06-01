#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

rm -rf outputs/vanilla_scaled outputs/ultraedit_scaled scoring/scores.json

python3 -m data.prepare_ultraeditbench_subset --limit 64
export DATA_OFFSET=0
export MAX_EDITS=64
export TURN_SIZE=16
export ETA=1e-4
export EDIT_MODULE=model.layers.22.mlp.down_proj
bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate.sh \
  --data data/ultraeditbench_qa/edits.jsonl \
  --offset 0 \
  --max-edits 64 \
  --require-methods vanilla ultraedit
