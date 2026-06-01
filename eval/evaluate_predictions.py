from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_METHODS = {
    "vanilla": ("baseline-dir", "outputs/vanilla_scaled"),
    "ultraedit": ("ultraedit-dir", "outputs/ultraedit_scaled"),
}


def load_jsonl(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def exact_match(prediction: str, target: str) -> bool:
    return prediction.strip().lower() == target.strip().lower()


def expected_rows(data_path: Path, offset: int, max_edits: int) -> list[dict[str, str]]:
    rows = load_jsonl(data_path)[offset : offset + max_edits]
    if not rows:
        raise ValueError(f"No canonical rows selected from {data_path} with offset={offset}, max_edits={max_edits}")
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Canonical data slice contains duplicate ids: {data_path}")
    return rows


def prediction_by_id(path: Path, expected_ids: set[str]) -> dict[str, dict]:
    if not path.exists():
        raise FileNotFoundError(f"Missing prediction artifact: {path}")
    rows = load_jsonl(path)
    if not rows:
        raise ValueError(f"Prediction artifact is empty: {path}")
    by_id = {}
    for row in rows:
        row_id = str(row.get("id", ""))
        if not row_id:
            raise ValueError(f"Prediction row without id in {path}")
        if row_id in by_id:
            raise ValueError(f"Duplicate prediction id {row_id!r} in {path}")
        by_id[row_id] = row
    found_ids = set(by_id)
    if found_ids != expected_ids:
        missing = sorted(expected_ids - found_ids)
        extra = sorted(found_ids - expected_ids)
        raise ValueError(f"Prediction ids in {path} do not match canonical data. Missing={missing[:5]}, extra={extra[:5]}")
    return by_id


def score_file(path: Path, canonical_rows: list[dict[str, str]]) -> dict[str, float]:
    predictions = prediction_by_id(path, {row["id"] for row in canonical_rows})
    eff = []
    gen = []
    spe = []
    for row in canonical_rows:
        pred = predictions[row["id"]]
        eff.append(exact_match(pred.get("edit_prediction", ""), row["target"]))
        gen.append(exact_match(pred.get("generalization_prediction", ""), row["target"]))
        spe.append(exact_match(pred.get("unrelated_prediction", ""), row["unrelated_target"]))
    return {
        "efficacy": 100.0 * sum(eff) / len(eff),
        "generalization": 100.0 * sum(gen) / len(gen),
        "specificity": 100.0 * sum(spe) / len(spe),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_name", nargs="?", help="Optional run label accepted for script compatibility.")
    parser.add_argument("--data", default="data/ultraeditbench_qa/edits.jsonl")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-edits", type=int, default=64)
    parser.add_argument("--ultraedit-dir", default="outputs/ultraedit_scaled")
    parser.add_argument("--baseline-dir", default="outputs/vanilla_scaled")
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument(
        "--require-methods",
        nargs="+",
        choices=sorted(DEFAULT_METHODS),
        default=None,
        help="Methods whose prediction artifacts must exist and contain rows.",
    )
    args = parser.parse_args()
    canonical_rows = expected_rows(Path(args.data), args.offset, args.max_edits)

    paths = {
        "vanilla": Path(args.baseline_dir) / "predictions.jsonl",
        "ultraedit": Path(args.ultraedit_dir) / "predictions.jsonl",
    }
    # The final paper-level score reports the reproduced proposed method.
    # Baseline diagnostics can still be requested explicitly, but the scaled
    # Qwen-1.5B vanilla score is not the same experiment as the paper's
    # pre-edit 7B model reference and should not be compared as if it were.
    required = set(args.require_methods or ["ultraedit"])
    results = {}
    for method in sorted(required):
        results[method] = score_file(paths[method], canonical_rows)
    scores = {"experiments": {"scaled_lifelong_qa": {"results": results}}}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
