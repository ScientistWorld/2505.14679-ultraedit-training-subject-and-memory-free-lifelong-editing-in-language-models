#!/bin/bash
# Score the visible train split and held-out test split from the existing
# prediction artifacts. This is post-hoc evaluation only; it does not retrain or
# rerun the method.

set -euo pipefail

cd /home/user

bash scripts/evaluate_train.sh /home/user/checkpoints
bash scripts/evaluate_test.sh /home/user/checkpoints
