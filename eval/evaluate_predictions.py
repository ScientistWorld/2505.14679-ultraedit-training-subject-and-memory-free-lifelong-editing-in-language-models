from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def exact_match(prediction: str, target: str) -> bool:
    return prediction.strip().lower() == target.strip().lower()


def score_value(row: dict, score_key: str, answer: str, path: Path) -> float:
    scores = row.get(score_key)
    if not isinstance(scores, dict) or not scores:
        raise ValueError(f"Prediction row {row.get('id')!r} in {path} is missing non-empty {score_key}")
    if answer not in scores:
        raise ValueError(f"Prediction row {row.get('id')!r} in {path} lacks score for answer {answer!r}")
    return float(scores[answer])


def target_margin(row: dict, score_key: str, target: str, path: Path) -> float:
    scores = row.get(score_key)
    if not isinstance(scores, dict) or not scores:
        raise ValueError(f"Prediction row {row.get('id')!r} in {path} is missing non-empty {score_key}")
    if target not in scores:
        raise ValueError(f"Prediction row {row.get('id')!r} in {path} lacks score for target {target!r}")
    target_score = float(scores[target])
    distractor_scores = [float(value) for answer, value in scores.items() if answer != target]
    if not distractor_scores:
        raise ValueError(f"Prediction row {row.get('id')!r} in {path} has no distractors in {score_key}")
    return target_score - max(distractor_scores)


def leakage_pressure(row: dict, score_key: str, leaked_answer: str, intended_answer: str, path: Path) -> float:
    return score_value(row, score_key, leaked_answer, path) - score_value(row, score_key, intended_answer, path)


def expected_rows(data_path: Path, offset: int, max_edits: int) -> list[dict[str, str]]:
    rows = load_jsonl(data_path)[offset : offset + max_edits]
    if not rows:
        raise ValueError(f"No canonical rows selected from {data_path} with offset={offset}, max_edits={max_edits}")
    if len(rows) != max_edits:
        raise ValueError(
            f"Expected {max_edits} canonical rows from {data_path} with offset={offset}, got {len(rows)}"
        )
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
    edit_margins = []
    generalization_margins = []
    specificity_margins = []
    target_leakage = []
    for row in canonical_rows:
        pred = predictions[row["id"]]
        eff.append(exact_match(pred.get("edit_prediction", ""), row["target"]))
        gen.append(exact_match(pred.get("generalization_prediction", ""), row["target"]))
        spe.append(exact_match(pred.get("unrelated_prediction", ""), row["unrelated_target"]))
        edit_margins.append(target_margin(pred, "edit_scores", row["target"], path))
        generalization_margins.append(target_margin(pred, "generalization_scores", row["target"], path))
        specificity_margins.append(target_margin(pred, "unrelated_scores", row["unrelated_target"], path))
        target_leakage.append(leakage_pressure(pred, "edit_scores", row["unrelated_target"], row["target"], path))
        target_leakage.append(
            leakage_pressure(pred, "generalization_scores", row["unrelated_target"], row["target"], path)
        )
        target_leakage.append(leakage_pressure(pred, "unrelated_scores", row["target"], row["unrelated_target"], path))
    return {
        "efficacy": 100.0 * sum(eff) / len(eff),
        "generalization": 100.0 * sum(gen) / len(gen),
        "specificity": 100.0 * sum(spe) / len(spe),
        "edit_margin": sum(edit_margins) / len(edit_margins),
        "generalization_margin": sum(generalization_margins) / len(generalization_margins),
        "specificity_margin": sum(specificity_margins) / len(specificity_margins),
        "target_leakage": sum(target_leakage) / len(target_leakage),
    }


def canonical_method_name(prediction_dir: Path) -> str:
    return prediction_dir.name.removesuffix("_scaled")


def add_prediction_path(paths: dict[str, Path], method: str, predictions: Path) -> None:
    if method in paths and paths[method].resolve() != predictions.resolve():
        fallback = predictions.parent.name
        if fallback in paths and paths[fallback].resolve() != predictions.resolve():
            raise ValueError(f"Ambiguous prediction directories for method {method!r} and {fallback!r}")
        paths[fallback] = predictions
        return
    paths[method] = predictions


def discover_prediction_paths(baseline_dir: Path, ultraedit_dir: Path, outputs_root: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    add_prediction_path(paths, "vanilla", baseline_dir / "predictions.jsonl")
    add_prediction_path(paths, "ultraedit", ultraedit_dir / "predictions.jsonl")
    if outputs_root.exists():
        for prediction_file in sorted(outputs_root.glob("*/predictions.jsonl")):
            add_prediction_path(paths, canonical_method_name(prediction_file.parent), prediction_file)
    return {method: path for method, path in paths.items() if path.exists()}


def selected_methods(required_methods: list[str] | None, paths: dict[str, Path]) -> list[str]:
    if required_methods:
        missing = [method for method in required_methods if method not in paths]
        if missing:
            raise FileNotFoundError(f"Required methods have no prediction artifacts: {missing}")
        return sorted(required_methods)
    if not paths:
        raise FileNotFoundError("No prediction artifacts found under outputs/*/predictions.jsonl")
    return sorted(paths)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_name", nargs="?", help="Optional run label accepted for script compatibility.")
    parser.add_argument("--data", default="data/ultraeditbench_qa/edits.jsonl")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-edits", type=int, default=64)
    parser.add_argument("--ultraedit-dir", default="outputs/ultraedit_scaled")
    parser.add_argument("--baseline-dir", default="outputs/vanilla_scaled")
    parser.add_argument("--outputs-root", default="outputs")
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument(
        "--require-methods",
        nargs="+",
        default=None,
        help="Methods whose prediction artifacts must exist and contain rows.",
    )
    args = parser.parse_args()
    canonical_rows = expected_rows(Path(args.data), args.offset, args.max_edits)

    paths = discover_prediction_paths(Path(args.baseline_dir), Path(args.ultraedit_dir), Path(args.outputs_root))
    methods = selected_methods(args.require_methods, paths)
    results = {method: score_file(paths[method], canonical_rows) for method in methods}
    scores = {"experiments": {"scaled_lifelong_qa": {"results": results}}}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
