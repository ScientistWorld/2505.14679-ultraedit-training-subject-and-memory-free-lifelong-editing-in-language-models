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

download_file() {
  local url="$1"
  local output="$2"
  if [ ! -s "$output" ]; then
    curl -L --fail --retry 3 -C - -o "$output" "$url"
  fi
}

MODEL_DIR=data/downloads/Qwen2.5-1.5B-Instruct
MODEL_BASE=https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/main
mkdir -p "$MODEL_DIR"
for file in \
  LICENSE \
  config.json \
  generation_config.json \
  merges.txt \
  model.safetensors \
  tokenizer.json \
  tokenizer_config.json \
  vocab.json
do
  download_file "$MODEL_BASE/$file" "$MODEL_DIR/$file"
done

download_file \
  https://huggingface.co/datasets/XiaojieGu/UltraEditBench/resolve/main/UltraEditBench_2M.json \
  data/downloads/UltraEditBench_2M.json

python3 -m data.prepare_ultraeditbench_subset --limit 32
