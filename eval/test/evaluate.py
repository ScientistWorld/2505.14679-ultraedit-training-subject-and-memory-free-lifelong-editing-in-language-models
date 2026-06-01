from __future__ import annotations

import argparse
import json
from pathlib import Path


EXPERIMENT_NAME = "scaled_lifelong_qa"
SLICE_NAME = "test"
DEFAULT_DATA = "data/ultraeditbench_qa/edits.jsonl"
DEFAULT_OUTPUT = "scoring/scores_test.json"
DEFAULT_TRAIN_SCORES = "scoring/scores_train.json"
TEST_INDICES = (1, 5, 7, 12, 13, 14, 20, 31, 33, 36, 42, 43, 50, 52, 56, 58)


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
    if len(rows) <= max(TEST_INDICES):
        raise ValueError(
            f"Test split requires at least {max(TEST_INDICES) + 1} rows; "
            f"got {len(rows)} from {data_path}"
        )
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Canonical data slice contains duplicate ids: {data_path}")
    selected = [rows[index] for index in TEST_INDICES]
    if not selected:
        raise ValueError("Test slice is empty; increase --max-edits")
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
        raise ValueError(f"Prediction ids in {path} are missing test-slice ids: {missing[:5]}")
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


def methods_from_train_scores(path: Path) -> list[str]:
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    experiments = data.get("experiments", data)
    exp = experiments.get(EXPERIMENT_NAME, {})
    results = exp.get("results", exp)
    return sorted(method for method, scores in results.items() if not method.startswith("_") and isinstance(scores, dict))


def selected_methods(args: argparse.Namespace, paths: dict[str, Path]) -> list[str]:
    train_methods = methods_from_train_scores(Path(args.train_scores))
    explicit_methods = list(args.require_methods or [])
    if train_methods:
        methods = sorted(set(train_methods) | set(explicit_methods))
    elif explicit_methods:
        methods = sorted(explicit_methods)
    else:
        methods = sorted(paths)
    if not methods:
        raise FileNotFoundError("No methods to score; run the train evaluator or provide prediction artifacts")
    missing = [method for method in methods if method not in paths]
    if missing:
        raise FileNotFoundError(f"Methods have no prediction artifacts for test scoring: {missing}")
    return methods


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
    parser.add_argument("--train-scores", default=DEFAULT_TRAIN_SCORES)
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
            "relative_indices": list(TEST_INDICES),
            "num_examples": len(canonical_rows),
            "train_scores": args.train_scores,
        },
        "experiments": {EXPERIMENT_NAME: {"results": results}},
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
