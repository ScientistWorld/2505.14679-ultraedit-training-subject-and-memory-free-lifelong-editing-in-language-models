#!/bin/bash
# Re-score the reusable train/test artifacts and the main reproduction
# artifacts. This is a CPU-only post-hoc validation job; use
# scripts/reproduce.sh when the model predictions need to be regenerated.

set -euo pipefail

cd /home/user

bash scripts/evaluate_train.sh /home/user/checkpoints
bash scripts/evaluate_test.sh /home/user/checkpoints
bash scripts/evaluate.sh \
  --data data/ultraeditbench_qa/edits.jsonl \
  --offset 0 \
  --max-edits 64 \
  --require-methods vanilla ultraedit
