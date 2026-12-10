"""Build the visible (train) lifelong-editing stream from UltraEditBench.

Source: the public UltraEditBench_2M.json (fetched by scripts/download.sh).

Every UltraEditBench row is assigned to one of four disjoint buckets by a
hash of its ``case_id``.  The visible train stream uses bucket 0 for edit
requests and bucket 2 for unrelated probes; the hidden test (built inside
``eval/test/``) draws from the other buckets with its own private order, so
nothing here can regenerate the test.

Paraphrase probes are not the public ``rephrase_prompt`` (an editor could look
those up); they come from data/ultraedit_stream/train_paraphrases.jsonl,
generated from the edit prompt by data/paraphrase.py.  Edit rows without an
accepted paraphrase are skipped.

Outputs (tracked in git):
  data/ultraedit_stream/train_edits.jsonl
      {"id", "prompt", "target", "paraphrase_prompt"}   -- 20,000 rows, in stream order
  data/ultraedit_stream/train_unrelated.jsonl
      {"id", "prompt", "target"}                        -- 50,000 unrelated probe candidates

All prompts use the template ``Question: <question>\\nAnswer:`` and every
target starts with a single space.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

N_EDITS = 20_000
N_UNRELATED = 50_000
BUCKET_SALT = "ultragym-v1:"
TRAIN_ORDER_SALT = "ultragym-train-order-v1:"
PARAPHRASES = Path(__file__).resolve().parent / "ultraedit_stream/train_paraphrases.jsonl"


def bucket(case_id: str) -> int:
    return int(hashlib.sha256((BUCKET_SALT + case_id).encode()).hexdigest()[:8], 16) % 4


def order_key(salt: str, case_id: str) -> str:
    return hashlib.sha256((salt + case_id).encode()).hexdigest()


def clean_text(value: str) -> str:
    return " ".join(str(value).strip().split())


def valid_answer(value: str) -> bool:
    text = clean_text(value)
    if not (2 <= len(text) <= 32) or not text.isascii():
        return False
    if any(mark in text for mark in (":", "/", "\\", "(", ")", "[", "]", "{", "}")):
        return False
    return len(text.split()) <= 4


def valid_question(value: str) -> bool:
    text = clean_text(value)
    return 8 <= len(text) <= 300


def template(question: str) -> str:
    return f"Question: {clean_text(question)}\nAnswer:"


def target(answer: str) -> str:
    return " " + clean_text(answer)


def usable(row: dict) -> bool:
    keys = ("case_id", "prompt", "ans", "rephrase_prompt", "loc", "loc_ans")
    if any(not isinstance(row.get(k), str) for k in keys):
        return False
    if not (valid_answer(row["ans"]) and valid_answer(row["loc_ans"])):
        return False
    if not all(valid_question(row[k]) for k in ("prompt", "rephrase_prompt", "loc")):
        return False
    if clean_text(row["prompt"]).lower() == clean_text(row["rephrase_prompt"]).lower():
        return False
    return True


def build(source: Path, out_dir: Path, n_edits: int = N_EDITS, n_unrelated: int = N_UNRELATED,
          public_paraphrases: bool = False) -> None:
    para = None
    if not public_paraphrases:
        para = {d["case_id"]: d["paraphrase"] for d in map(json.loads, PARAPHRASES.read_text().splitlines())}
    rows = json.loads(source.read_text(encoding="utf-8"))
    edit_pool = [r for r in rows if usable(r) and bucket(str(r["case_id"])) == 0]
    unrel_pool = [r for r in rows if usable(r) and bucket(str(r["case_id"])) == 2]
    del rows
    edit_pool.sort(key=lambda r: order_key(TRAIN_ORDER_SALT, str(r["case_id"])))
    unrel_pool.sort(key=lambda r: order_key(TRAIN_ORDER_SALT + "unrelated:", str(r["case_id"])))

    edits: list[dict] = []
    seen_prompts: set[str] = set()
    for r in edit_pool:
        p = template(r["prompt"])
        if para is None:
            q = template(r["rephrase_prompt"])
        elif str(r["case_id"]) in para:
            q = template(para[str(r["case_id"])])
        else:
            continue
        if p.lower() in seen_prompts or q.lower() in seen_prompts:
            continue
        seen_prompts.add(p.lower())
        seen_prompts.add(q.lower())
        edits.append({"id": f"tr-{len(edits):05d}", "prompt": p, "target": target(r["ans"]), "paraphrase_prompt": q})
        if len(edits) == n_edits:
            break
    if len(edits) < n_edits:
        raise RuntimeError(f"only {len(edits)} usable train edit rows")

    unrelated: list[dict] = []
    for r in unrel_pool:
        p = template(r["loc"])
        if p.lower() in seen_prompts:
            continue
        seen_prompts.add(p.lower())
        unrelated.append({"id": f"tu-{len(unrelated):05d}", "prompt": p, "target": target(r["loc_ans"])})
        if len(unrelated) == n_unrelated:
            break
    if len(unrelated) < n_unrelated:
        raise RuntimeError(f"only {len(unrelated)} usable train unrelated rows")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_edits.jsonl").write_text("".join(json.dumps(r, ensure_ascii=True) + "\n" for r in edits))
    (out_dir / "train_unrelated.jsonl").write_text("".join(json.dumps(r, ensure_ascii=True) + "\n" for r in unrelated))
    print(f"wrote {len(edits)} edits and {len(unrelated)} unrelated probes to {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/downloads/UltraEditBench_2M.json")
    ap.add_argument("--out-dir", default="data/ultraedit_stream")
    ap.add_argument("--n-edits", type=int, default=N_EDITS)
    ap.add_argument("--n-unrelated", type=int, default=N_UNRELATED)
    ap.add_argument("--public-paraphrases", action="store_true",
                    help="analysis only: use the public rephrase_prompt (e.g. for streams longer than the generated set)")
    args = ap.parse_args()
    build(Path(args.source), Path(args.out_dir), args.n_edits, args.n_unrelated, args.public_paraphrases)


if __name__ == "__main__":
    main()
