#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 3.9 GB
# Estimated disk usage after extraction: 3.9 GB
#
# This script writes only to workspace-local paths so a fresh clone can
# repopulate every required external artifact.

set -e

cd /home/user

mkdir -p data/downloads

if [ ! -e data/downloads/Qwen2.5-1.5B-Instruct ]; then
  huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
    --local-dir data/downloads/Qwen2.5-1.5B-Instruct \
    --local-dir-use-symlinks False
fi

if [ ! -s data/downloads/UltraEditBench_2M.json ]; then
  curl -L --fail --retry 3 \
    -o data/downloads/UltraEditBench_2M.json \
    https://huggingface.co/datasets/XiaojieGu/UltraEditBench/resolve/main/UltraEditBench_2M.json
fi

python3 -m data.prepare_ultraeditbench_subset --limit 32
