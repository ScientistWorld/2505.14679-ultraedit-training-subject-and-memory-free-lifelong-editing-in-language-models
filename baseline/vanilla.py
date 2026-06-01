from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_jsonl(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def generate(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
    with torch.no_grad():
        ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(ids[0, inputs.input_ids.shape[1] :], skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", default="data/scaled_qa/edits.jsonl")
    parser.add_argument("--output-dir", default="outputs/vanilla_scaled")
    parser.add_argument("--max-edits", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=6)
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_jsonl(Path(args.data))[: args.max_edits]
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
    preds = []
    for row in rows:
        item = {"id": row["id"], "target": row["target"], "unrelated_target": row["unrelated_target"]}
        for field in ("edit_prompt", "generalization_prompt", "unrelated_prompt"):
            item[field.replace("_prompt", "_prediction")] = generate(model, tokenizer, row[field], args.max_new_tokens)
        preds.append(item)
    (out / "predictions.jsonl").write_text("\n".join(json.dumps(x) for x in preds) + "\n")
    (out / "run_info.json").write_text(json.dumps({"model": args.model, "max_edits": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
