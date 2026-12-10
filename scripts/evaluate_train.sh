#!/bin/bash
# Visible (train) evaluation. Runs every editor under editors/ on the visible
# 20,000-edit stream in data/ultraedit_stream/ and writes scoring/scores_train.json.
# Optional: --methods <names...> (subset), --max-edits N (quick, not comparable).
set -euo pipefail
cd /home/user
mkdir -p scoring
python3 -m eval.train.evaluate "$@"
