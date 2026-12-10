"""Generate the hidden test's paraphrase probes (eval/test/ only; GPU, run once).

Generalization is measured on paraphrases that exist nowhere outside this
directory: they are sampled from the pinned base chat model with a private
instruction and seed, from the edit prompt (not from the public
``rephrase_prompt``, which an editor could look up).  Accepted paraphrases keep
the subject verbatim and do not reveal the answer.

    python3 -m eval.test.paraphrase && python3 -m eval.test.build_test_set

Output: eval/test/paraphrases.bin (obfuscated {case_id: paraphrase}).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from eval.test.build_test_set import PRIVATE_SALT, bucket, clean_text, order_key, template, usable, valid_question
from eval.test.codec import encode

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL_DIR = ROOT / "data/downloads/Qwen2.5-1.5B-Instruct"
N_CANDIDATES = 30_000
SEED = 918_273_645
INSTRUCTION = (
    "Here is a trivia question. Ask the very same question again, phrased differently, as a single question. "
    "Copy any names, titles and numbers exactly. Output nothing except the new question.\n\n{q}"
)
ATTEMPTS = ({"temperature": 1.0, "top_p": 0.95, "top_k": 50}, {"temperature": 0.8, "top_p": 0.9, "top_k": 50})


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def clean_output(text: str) -> str:
    t = text.strip().split("\n")[0].strip().strip('"').strip("'").strip()
    for pre in ("new question:", "rephrased question:", "rewritten question:", "paraphrased question:", "question:"):
        if t.lower().startswith(pre):
            t = t[len(pre):].strip().strip('"').strip("'").strip()
    return clean_text(t)


def accept(row: dict, para: str) -> bool:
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


def candidates(source: Path, n: int) -> list[dict]:
    rows = json.loads(source.read_text(encoding="utf-8"))
    pool = [r for r in rows if usable(r) and bucket(str(r["case_id"])) == 1]
    del rows
    pool.sort(key=lambda r: order_key(PRIVATE_SALT, str(r["case_id"])))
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
    ap.add_argument("--source", default=str(ROOT / "data/downloads/UltraEditBench_2M.json"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    rows = candidates(Path(args.source), N_CANDIDATES)
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16).to(args.device).eval()
    accepted: dict[str, str] = {}
    pending = rows
    for k, sampling in enumerate(ATTEMPTS):
        outs: list[str] = []
        for s in range(0, len(pending), args.batch_size):
            chunk = pending[s : s + args.batch_size]
            texts = [tok.apply_chat_template([{"role": "user", "content": INSTRUCTION.format(q=clean_text(r["prompt"]))}],
                                             tokenize=False, add_generation_prompt=True) for r in chunk]
            enc = tok(texts, return_tensors="pt", padding=True).to(args.device)
            torch.manual_seed(SEED + 104_729 * k + s)
            with torch.no_grad():
                gen = model.generate(**enc, do_sample=True, max_new_tokens=64, pad_token_id=tok.pad_token_id, **sampling)
            outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            print(f"  {min(s + args.batch_size, len(pending))}/{len(pending)}", flush=True)
        left = []
        for r, o in zip(pending, outs):
            para = clean_output(o)
            if accept(r, para):
                accepted[str(r["case_id"])] = para
            else:
                left.append(r)
        print(f"attempt {k}: accepted {len(pending) - len(left)} / {len(pending)}", flush=True)
        pending = left
    (HERE / "paraphrases.bin").write_bytes(encode(accepted))
    print(f"test paraphrases: {len(accepted)} accepted ({len(accepted) / len(rows):.1%} of {len(rows)} candidates)")


if __name__ == "__main__":
    main()
