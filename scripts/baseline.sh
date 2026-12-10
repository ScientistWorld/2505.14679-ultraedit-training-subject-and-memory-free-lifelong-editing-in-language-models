#!/bin/bash
# Run and score the baselines (editors/vanilla: no edit; editors/finetune: per-turn
# fine-tuning) on the visible train stream. Writes scoring/scores_baseline.json.
set -euo pipefail
cd /home/user
python3 -m eval.train.evaluate --methods vanilla finetune --output scoring/scores_baseline.json "$@"
