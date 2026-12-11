#!/bin/bash
# Review reruns, each from a fresh copy of the final workspace on one GPU.
# 1. Stored hidden test (every editor under editors/):
bash scripts/evaluate_test.sh
# 2. New edit order (stream seed 7): reference, claimed better variant, frozen-normalization
#    ablation and the review probe, collected in one editors root:
mkdir -p editors_v && cp -r editors/ultraedit hardening/editors/better_preserve_3e2 \
  hardening/editors/weak_frozen_norm redteam/review/editors/probe_frozen_preserve3e2 editors_v/
python3 -m eval.test.evaluate --editors-root editors_v --stream-seed 7 --output vout/vseed7_test.json --work-root tmp/vwork
