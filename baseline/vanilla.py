from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.prediction import evaluate_rows, load_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", default="data/scaled_qa/edits.jsonl")
    parser.add_argument("--output-dir", default="outputs/vanilla_scaled")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-edits", type=int, default=8)
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_jsonl(Path(args.data))[args.offset : args.offset + args.max_edits]
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    preds = evaluate_rows(model, tokenizer, rows)
    (out / "predictions.jsonl").write_text("\n".join(json.dumps(x) for x in preds) + "\n")
    (out / "run_info.json").write_text(json.dumps({
        "model": args.model,
        "data": args.data,
        "offset": args.offset,
        "max_edits": len(rows),
    }, indent=2))


if __name__ == "__main__":
    main()
