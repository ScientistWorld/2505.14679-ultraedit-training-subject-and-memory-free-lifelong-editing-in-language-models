#!/bin/bash
# Download all data and models needed for this environment (idempotent).
#
# Run on a node with internet access BEFORE building the container or
# submitting compute jobs.
#
# Estimated total download size: 3.9 GB (model 3.1 GB, UltraEditBench 0.8 GB)
# Estimated disk usage after extraction: 3.9 GB
set -euo pipefail
cd /home/user
mkdir -p data/downloads

download_file() {
  local url="$1" output="$2"
  if [ ! -s "$output" ]; then
    curl -L --fail --retry 3 -C - -o "$output.part" "$url"
    mv "$output.part" "$output"
  fi
}

# Base model, pinned to the revision whose hashes eval/ verifies.
MODEL_DIR=data/downloads/Qwen2.5-1.5B-Instruct
MODEL_REV=989aa7980e4cf806f80c7fef2b1adb7bc71aa306
MODEL_BASE=https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/$MODEL_REV
mkdir -p "$MODEL_DIR"
for file in LICENSE config.json generation_config.json merges.txt model.safetensors \
            tokenizer.json tokenizer_config.json vocab.json; do
  download_file "$MODEL_BASE/$file" "$MODEL_DIR/$file"
done

# UltraEditBench (paper's benchmark, public).
download_file \
  https://huggingface.co/datasets/XiaojieGu/UltraEditBench/resolve/main/UltraEditBench_2M.json \
  data/downloads/UltraEditBench_2M.json

# Visible train stream (tracked in git; rebuilt only if missing).
[ -s data/ultraedit_stream/train_edits.jsonl ] || python3 -m data.build_streams
