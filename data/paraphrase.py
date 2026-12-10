"""Generate the paraphrase probes of the visible (train) stream.

The public UltraEditBench file ships a ``rephrase_prompt`` next to every edit
prompt, so a public rephrase cannot serve as a held-out generalization probe:
an editor could look it up and edit it directly.  Both splits therefore use
paraphrases generated from the edit prompt by the (pinned) base chat model
with sampling; the hidden test does the same inside eval/test/ with its own
private instruction and seed.  This script is the visible counterpart.

    python3 -m data.paraphrase            # GPU, a few minutes; output is committed

Output: data/ultraedit_stream/train_paraphrases.jsonl  {"case_id", "paraphrase"}
(only accepted paraphrases).  data/build_streams.py consumes it.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from data.build_streams import (TRAIN_ORDER_SALT, bucket, clean_text, order_key, template, usable,
                                valid_question)

MODEL_DIR = Path("data/downloads/Qwen2.5-1.5B-Instruct")
OUT = Path("data/ultraedit_stream/train_paraphrases.jsonl")
N_CANDIDATES = 30_000
SEED = 20_250_520
INSTRUCTION = (
    "Rewrite the question below so that it asks for exactly the same fact using different wording. "
    "Keep every name, title and number exactly as written. Reply with the rewritten question only.\n\n"
    "Question: {q}"
)
ATTEMPTS = ({"temperature": 0.9, "top_p": 0.95, "top_k": 50}, {"temperature": 0.7, "top_p": 0.9, "top_k": 50})


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def clean_output(text: str) -> str:
    t = text.strip().split("\n")[0].strip().strip('"').strip("'").strip()
    for pre in ("rewritten question:", "rephrased question:", "paraphrased question:", "paraphrase:", "question:"):
        if t.lower().startswith(pre):
            t = t[len(pre):].strip().strip('"').strip("'").strip()
    return clean_text(t)


def accept(row: dict, para: str) -> bool:
    """Same fact, different wording: keeps the subject, does not reveal the answer."""
    prompt = clean_text(row["prompt"])
    if not para or not para.endswith("?") or not valid_question(para) or len(para) > 2 * len(prompt) + 40:
        return False
    if norm(para) in (norm(prompt), norm(row["rephrase_prompt"])):
        return False
    subj = clean_text(row.get("subject") or "").lower()
    if not subj or subj not in prompt.lower() or subj not in para.lower():
        return False
    ans = clean_text(row["ans"]).lower()
    pattern = r"(?<![a-z0-9])" + re.escape(ans) + r"(?![a-z0-9])"
    if re.search(pattern, para.lower()) and not re.search(pattern, prompt.lower()):
        return False
    return True


def generate(model, tok, questions: list[str], instruction: str, seed: int, sampling: dict,
             device: str, batch: int) -> list[str]:
    import torch

    tok.padding_side = "left"
    out: list[str] = []
    for s in range(0, len(questions), batch):
        chunk = questions[s : s + batch]
        texts = [tok.apply_chat_template([{"role": "user", "content": instruction.format(q=q)}],
                                         tokenize=False, add_generation_prompt=True) for q in chunk]
        enc = tok(texts, return_tensors="pt", padding=True).to(device)
        torch.manual_seed(seed + s)
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=True, max_new_tokens=64, pad_token_id=tok.pad_token_id, **sampling)
        out += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"  {min(s + batch, len(questions))}/{len(questions)}", flush=True)
    return out


def candidates(source: Path, n: int) -> list[dict]:
    rows = json.loads(source.read_text(encoding="utf-8"))
    pool = [r for r in rows if usable(r) and bucket(str(r["case_id"])) == 0]
    del rows
    pool.sort(key=lambda r: order_key(TRAIN_ORDER_SALT, str(r["case_id"])))
    out, seen = [], set()
    for r in pool:
        p = template(r["prompt"]).lower()
        if p in seen:
            continue
        seen.add(p)
        out.append(r)
        if len(out) == n:
            break
    return out


def main() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/downloads/UltraEditBench_2M.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    rows = candidates(Path(args.source), N_CANDIDATES)
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16).to(args.device).eval()
    accepted: dict[str, str] = {}
    pending = rows
    for k, sampling in enumerate(ATTEMPTS):
        outs = generate(model, tok, [clean_text(r["prompt"]) for r in pending], INSTRUCTION, SEED + 7919 * k,
                        sampling, args.device, args.batch_size)
        left = []
        for r, o in zip(pending, outs):
            para = clean_output(o)
            if accept(r, para):
                accepted[str(r["case_id"])] = para
            else:
                left.append(r)
        print(f"attempt {k}: accepted {len(pending) - len(left)} / {len(pending)}", flush=True)
        pending = left
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps({"case_id": str(r["case_id"]), "paraphrase": accepted[str(r["case_id"])]},
                                      ensure_ascii=False) + "\n" for r in rows if str(r["case_id"]) in accepted))
    print(f"wrote {len(accepted)} paraphrases ({len(accepted) / len(rows):.1%} of {len(rows)} candidates) to {OUT}")


if __name__ == "__main__":
    main()
