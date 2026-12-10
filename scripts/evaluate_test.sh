#!/bin/bash
# Hidden test. Runs with no arguments: every editor under editors/ is run on the
# hidden 20,000-edit stream held in eval/test/ and scored by the evaluator from
# the weight delta it returns. Writes scoring/scores_test.json (replaced, never merged).
set -euo pipefail
cd /home/user
mkdir -p scoring
python3 -m eval.test.evaluate "$@"
