#!/bin/bash
# Held-out test-slice evaluation entry point.
#
# Mirrors scripts/evaluate.sh: it reads method prediction artifacts and writes a
# scoring JSON file. It does not import method/ or run inference.

set -euo pipefail

cd /home/user

mkdir -p scoring

python3 -m eval.test.evaluate "$@"
