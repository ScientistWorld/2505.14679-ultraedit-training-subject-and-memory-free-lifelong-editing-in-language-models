#!/bin/bash
# Re-run the packaged 64-edit UltraEdit reproduction inside the compute
# container. This is intentionally the verified deliverable path, not the
# failed 80-edit exploratory expansion.

set -e

cd /home/user

./scripts/reproduce.sh
python3 validate.py --compare
