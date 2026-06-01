from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterator


def iter_json_array(path: Path) -> Iterator[dict[str, str]]:
    decoder = json.JSONDecoder()
    buffer = ""
    started = False
    with path.open(encoding="utf-8") as handle:
        while chunk := handle.read(1 << 20):
            buffer += chunk
            while True:
                buffer = buffer.lstrip()
                if not started:
                    if not buffer:
                        break
                    if buffer[0] != "[":
                        raise ValueError(f"{path} is not a JSON array")
                    buffer = buffer[1:]
                    started = True
                    continue
                buffer = buffer.lstrip()
                if not buffer:
                    break
                if buffer[0] == "]":
                    return
                if buffer[0] == ",":
                    buffer = buffer[1:]
                    continue
                try:
                    item, end = decoder.raw_decode(buffer)
                except json.JSONDecodeError:
                    break
                yield item
                buffer = buffer[end:]


def normalized_answer(value: str) -> str:
    value = " ".join(str(value).strip().split())
    if not value:
        return ""
    return value if value.startswith(" ") else f" {value}"


def valid_answer(value: str) -> bool:
    text = str(value).strip()
    if not (2 <= len(text) <= 32) or "\n" in text:
        return False
    if not text.isascii():
        return False
    if any(mark in text for mark in (":", "/", "\\", "(", ")", "[", "]", "{", "}")):
        return False
    return len(text.split()) <= 4


def convert_row(row: dict[str, str]) -> dict[str, str] | None:
    required = ("case_id", "prompt", "ans", "rephrase_prompt", "loc", "loc_ans")
    if any(key not in row for key in required):
        return None
    if not all(valid_answer(row[key]) for key in ("ans", "loc_ans")):
        return None
    if row["prompt"].strip() == row["loc"].strip():
        return None
    return {
        "id": str(row["case_id"]),
        "edit_prompt": f"Question: {row['prompt'].strip()}\nAnswer:",
        "generalization_prompt": f"Question: {row['rephrase_prompt'].strip()}\nAnswer:",
        "target": normalized_answer(row["ans"]),
        "unrelated_prompt": f"Question: {row['loc'].strip()}\nAnswer:",
        "unrelated_target": normalized_answer(row["loc_ans"]),
    }


def build_subset(source: Path, output: Path, limit: int) -> None:
    selected: list[dict[str, str]] = []
    edit_prompts: set[str] = set()
    seen_answers: set[str] = set()
    for raw in iter_json_array(source):
        row = convert_row(raw)
        if row is None:
            continue
        if row["target"].lower() == row["unrelated_target"].lower():
            continue
        if row["target"].lower() in seen_answers:
            continue
        if row["unrelated_target"].lower() in seen_answers:
            continue
        selected.append(row)
        edit_prompts.add(row["edit_prompt"])
        seen_answers.add(row["target"].lower())
        if len(selected) >= limit * 3:
            break

    clean: list[dict[str, str]] = []
    for row in selected:
        if row["unrelated_prompt"] in edit_prompts:
            continue
        clean.append(row)
        if len(clean) == limit:
            break
    if len(clean) < limit:
        raise RuntimeError(f"Only found {len(clean)} clean rows, wanted {limit}")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(json.dumps(row, ensure_ascii=True) for row in clean) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/downloads/UltraEditBench_2M.json")
    parser.add_argument("--output", default="data/ultraeditbench_qa/edits.jsonl")
    parser.add_argument("--limit", type=int, default=32)
    args = parser.parse_args()
    build_subset(Path(args.source), Path(args.output), args.limit)


if __name__ == "__main__":
    main()
