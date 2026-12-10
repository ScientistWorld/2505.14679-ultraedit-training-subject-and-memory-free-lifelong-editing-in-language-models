#!/bin/bash
# Reproduce the reference end to end on the visible stream: rebuild the train
# stream from the public UltraEditBench file (idempotent), then run and score every
# editor (reference UltraEdit, unedited model, fine-tuning baseline).
# The hidden test (scripts/evaluate_test.sh) runs the same editors on eval/test/.
set -euo pipefail
cd /home/user
[ -s data/ultraedit_stream/train_edits.jsonl ] || python3 -m data.build_streams
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
