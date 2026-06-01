from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def composite(result: dict[str, float]) -> float:
    return (
        float(result.get("efficacy", 0.0))
        + float(result.get("generalization", 0.0))
        + float(result.get("specificity", 0.0))
    ) / 3.0


def trial_info(outputs_dir: Path, trial_tag: str) -> dict:
    info_path = outputs_dir / f"ultraedit_trial_{trial_tag}" / "run_info.json"
    if not info_path.exists():
        info_path = outputs_dir / f"ultraedit_eta_{trial_tag}" / "run_info.json"
    if not info_path.exists():
        return {"eta": float("inf"), "modules": []}
    return load_json(info_path)


def constraint_satisfied(row: dict, baseline: dict[str, float] | None) -> bool:
    result = row["ultraedit"]
    if baseline:
        keeps_generalization = result.get("generalization", 0.0) >= baseline.get("generalization", 0.0)
        keeps_specificity = result.get("specificity", 0.0) >= baseline.get("specificity", 0.0)
        improves_efficacy = result.get("efficacy", 0.0) > baseline.get("efficacy", 0.0)
        return keeps_generalization and keeps_specificity and improves_efficacy
    return False


def trial_key(row: dict, baseline: dict[str, float] | None) -> tuple:
    result = row["ultraedit"]
    comp = row["composite"]
    constraint_ok = constraint_satisfied(row, baseline)
    return (
        1 if constraint_ok else 0,
        float(result.get("efficacy", 0.0)),
        float(result.get("specificity", 0.0)),
        float(result.get("generalization", 0.0)),
        comp,
        -float(row.get("eta", float("inf"))),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scoring-dir", default="scoring")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument("--summary", default="scoring/sweep_summary.json")
    parser.add_argument(
        "--require-constraint",
        action="store_true",
        help="Exit non-zero unless the selected trial improves efficacy while preserving generalization and specificity.",
    )
    args = parser.parse_args()

    scoring_dir = Path(args.scoring_dir)
    outputs_dir = Path(args.outputs_dir)
    rows = []
    best = None
    score_paths = sorted(scoring_dir.glob("scores_trial_*.json"))
    if not score_paths:
        score_paths = sorted(scoring_dir.glob("scores_eta_*.json"))
    for path in score_paths:
        scores = load_json(path)
        results = scores["experiments"]["scaled_lifelong_qa"]["results"]
        result = results.get("ultraedit", results.get("ultraedit_scaled", {}))
        baseline = results.get("vanilla")
        tag = path.stem.removeprefix("scores_trial_").removeprefix("scores_eta_")
        info = trial_info(outputs_dir, tag)
        row = {
            "tag": tag,
            "eta": float(info.get("eta", float("inf"))),
            "modules": info.get("modules", []),
            "score_file": str(path),
            "composite": composite(result),
            "baseline": baseline,
            "ultraedit": result,
        }
        row["constraint_ok"] = constraint_satisfied(row, baseline)
        rows.append(row)
        if best is None or trial_key(row, baseline) > trial_key(best, best.get("baseline")):
            best = row

    if best is None:
        raise SystemExit("No scoring/scores_trial_*.json or scoring/scores_eta_*.json files found")
    if args.require_constraint and not best.get("constraint_ok", False):
        summary = {"best": best, "trials": rows}
        Path(args.summary).write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
        raise SystemExit("No sweep trial preserved generalization and specificity while improving efficacy")

    best_scores = load_json(Path(best["score_file"]))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(best_scores, indent=2) + "\n")

    best_dir = outputs_dir / f"ultraedit_trial_{best['tag']}"
    if not best_dir.exists():
        best_dir = outputs_dir / f"ultraedit_eta_{best['tag']}"
    target_dir = outputs_dir / "ultraedit_scaled"
    if best_dir.exists():
        if target_dir.exists():
            shutil.rmtree(target_dir)
        shutil.copytree(best_dir, target_dir)

    summary = {"best": best, "trials": rows}
    Path(args.summary).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
