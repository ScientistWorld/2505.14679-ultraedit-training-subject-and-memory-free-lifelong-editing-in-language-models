#!/bin/bash
# Standard evaluation entry point: the visible train evaluation of every editor
# under editors/, written to scoring/scores.json (same numbers as scores_train.json).
#   bash scripts/evaluate.sh                      # all editors
#   bash scripts/evaluate.sh --methods ultraedit  # a subset
set -euo pipefail
cd /home/user
mkdir -p scoring
python3 -m eval.train.evaluate --output scoring/scores.json "$@"
