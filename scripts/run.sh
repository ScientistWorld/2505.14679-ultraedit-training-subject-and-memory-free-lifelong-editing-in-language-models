#!/bin/bash
# Reproduce the reference end to end (no internet needed once scripts/download.sh ran):
#   1. visible train stream (tracked in git; rebuilt from the public file only if missing),
#   2. visible evaluation of every editor under editors/ -> scoring/scores_train.json (+ scores.json),
#   3. hidden test of every editor                      -> scoring/scores_test.json.
# editors/ultraedit is the reproduced paper method; vanilla and finetune are the baselines.
# The hardening verification behind HARDENING.md is hardening/run_verification.sh.
set -euo pipefail
cd /home/user
[ -s data/ultraedit_stream/train_edits.jsonl ] || python3 -m data.build_streams
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
bash scripts/evaluate_test.sh
