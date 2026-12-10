#!/bin/bash
# Run and score the paper's method (editors/ultraedit) on the visible train stream.
# Writes scoring/scores_method.json.  Extra args go to the evaluator (e.g. --max-edits 2000).
set -euo pipefail
cd /home/user
python3 -m eval.train.evaluate --methods ultraedit --output scoring/scores_method.json "$@"
