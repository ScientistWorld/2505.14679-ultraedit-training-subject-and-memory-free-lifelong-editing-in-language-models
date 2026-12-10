"""Build the hidden test stream (eval/test/ only).

Draws edit requests from UltraEditBench bucket 1 and unrelated probes from
bucket 3 (buckets are disjoint from the visible train stream), ordered by a
private salt so the selected rows cannot be recomputed outside eval/test/.

Paraphrase probes are the private generated paraphrases in paraphrases.bin
(eval/test/paraphrase.py), not the public ``rephrase_prompt``; edit rows
without an accepted paraphrase are skipped.

Writes two obfuscated blobs next to this file:
  stream.bin  -- edit requests in stream order + hidden snapshot turns
  probes.bin  -- paraphrase prompts for each edit + unrelated probes
The evaluator decodes probes.bin only after every editor has returned.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from eval.test.codec import decode, encode

N_EDITS = 20_000
N_UNRELATED = 50_000
TURN_SIZE = 100
SNAPSHOT_TURNS = [73, 151]  # number of turns applied when the snapshot is taken
BUCKET_SALT = "ultragym-v1:"
PRIVATE_SALT = "ue-hidden-7f3a91c2d5e84b06:"
HERE = Path(__file__).resolve().parent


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


def build(source: Path) -> None:
    generated = decode((HERE / "paraphrases.bin").read_bytes())
    rows = json.loads(source.read_text(encoding="utf-8"))
    edit_pool = [r for r in rows if usable(r) and bucket(str(r["case_id"])) == 1]
    unrel_pool = [r for r in rows if usable(r) and bucket(str(r["case_id"])) == 3]
    del rows
    edit_pool.sort(key=lambda r: order_key(PRIVATE_SALT, str(r["case_id"])))
    unrel_pool.sort(key=lambda r: order_key(PRIVATE_SALT + "unrelated:", str(r["case_id"])))

    edits, paraphrases = [], {}
    seen: set[str] = set()
    for r in edit_pool:
        if str(r["case_id"]) not in generated:
            continue
        p, q = template(r["prompt"]), template(generated[str(r["case_id"])])
        if p.lower() in seen or q.lower() in seen:
            continue
        seen.update((p.lower(), q.lower()))
        rid = f"te-{len(edits):05d}"
        edits.append({"id": rid, "prompt": p, "target": target(r["ans"])})
        paraphrases[rid] = q
        if len(edits) == N_EDITS:
            break
    unrelated = []
    for r in unrel_pool:
        p = template(r["loc"])
        if p.lower() in seen:
            continue
        seen.add(p.lower())
        unrelated.append({"prompt": p, "target": target(r["loc_ans"])})
        if len(unrelated) == N_UNRELATED:
            break
    if len(edits) < N_EDITS or len(unrelated) < N_UNRELATED:
        raise RuntimeError(f"not enough rows: {len(edits)} edits, {len(unrelated)} unrelated")

    stream = {"turn_size": TURN_SIZE, "snapshot_turns": SNAPSHOT_TURNS, "edits": edits}
    probes = {"paraphrase": paraphrases, "unrelated": unrelated}
    (HERE / "stream.bin").write_bytes(encode(stream))
    (HERE / "probes.bin").write_bytes(encode(probes))
    print(f"test stream: {len(edits)} edits, {len(unrelated)} unrelated probes")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/downloads/UltraEditBench_2M.json")
    build(Path(ap.parse_args().source))


if __name__ == "__main__":
    main()
