from __future__ import annotations

import argparse
import json
from pathlib import Path


EXPERIMENT_NAME = "scaled_lifelong_qa"
SLICE_NAME = "train"
DEFAULT_DATA = "data/ultraeditbench_qa/edits.jsonl"
DEFAULT_OUTPUT = "scoring/scores_train.json"
TRAIN_INDICES = (2, 3, 4, 10, 17, 22, 27, 28, 39, 40, 44, 46, 54, 55, 59, 60)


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


def selected_rows(data_path: Path, offset: int, max_edits: int) -> list[dict[str, str]]:
    rows = load_jsonl(data_path)[offset : offset + max_edits]
    if not rows:
        raise ValueError(f"No rows selected from {data_path} with offset={offset}, max_edits={max_edits}")
    if len(rows) <= max(TRAIN_INDICES):
        raise ValueError(
            f"Train split requires at least {max(TRAIN_INDICES) + 1} rows; "
            f"got {len(rows)} from {data_path}"
        )
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Canonical data slice contains duplicate ids: {data_path}")
    selected = [rows[index] for index in TRAIN_INDICES]
    if not selected:
        raise ValueError("Train slice is empty; increase --max-edits")
    return selected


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
    missing = sorted(expected_ids - set(by_id))
    if missing:
        raise ValueError(f"Prediction ids in {path} are missing train-slice ids: {missing[:5]}")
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
    name = prediction_dir.name
    return name.removesuffix("_scaled")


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


def selected_methods(args: argparse.Namespace, paths: dict[str, Path]) -> list[str]:
    if args.require_methods:
        missing = [method for method in args.require_methods if method not in paths]
        if missing:
            raise FileNotFoundError(f"Required methods have no prediction artifacts: {missing}")
        return sorted(args.require_methods)
    if not paths:
        raise FileNotFoundError("No prediction artifacts found under outputs/*/predictions.jsonl")
    return sorted(paths)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_name", nargs="?", help="Optional run label accepted for evaluate.sh compatibility.")
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-edits", type=int, default=64)
    parser.add_argument("--ultraedit-dir", default="outputs/ultraedit_scaled")
    parser.add_argument("--baseline-dir", default="outputs/vanilla_scaled")
    parser.add_argument("--outputs-root", default="outputs")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--require-methods", nargs="+", default=None)
    args = parser.parse_args()

    canonical_rows = selected_rows(Path(args.data), args.offset, args.max_edits)
    paths = discover_prediction_paths(Path(args.baseline_dir), Path(args.ultraedit_dir), Path(args.outputs_root))
    methods = selected_methods(args, paths)

    results = {method: score_file(paths[method], canonical_rows) for method in methods}
    scores = {
        "_metadata": {
            "slice": SLICE_NAME,
            "split": "calibrated_disjoint_indices",
            "data": args.data,
            "offset": args.offset,
            "max_edits": args.max_edits,
            "relative_indices": list(TRAIN_INDICES),
            "num_examples": len(canonical_rows),
        },
        "experiments": {EXPERIMENT_NAME: {"results": results}},
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
