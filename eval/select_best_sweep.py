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


def trial_eta(outputs_dir: Path, tag: str) -> float:
    info_path = outputs_dir / f"ultraedit_eta_{tag}" / "run_info.json"
    if not info_path.exists():
        return float("inf")
    return float(load_json(info_path).get("eta", float("inf")))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scoring-dir", default="scoring")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument("--summary", default="scoring/sweep_summary.json")
    args = parser.parse_args()

    scoring_dir = Path(args.scoring_dir)
    outputs_dir = Path(args.outputs_dir)
    rows = []
    best = None
    for path in sorted(scoring_dir.glob("scores_eta_*.json")):
        scores = load_json(path)
        results = scores["experiments"]["scaled_lifelong_qa"]["results"]
        result = results.get("ultraedit", results.get("ultraedit_scaled", {}))
        tag = path.stem.removeprefix("scores_eta_")
        row = {
            "tag": tag,
            "eta": trial_eta(outputs_dir, tag),
            "score_file": str(path),
            "composite": composite(result),
            "ultraedit": result,
        }
        rows.append(row)
        if best is None or (row["composite"], -row["eta"]) > (best["composite"], -best["eta"]):
            best = row

    if best is None:
        raise SystemExit("No scoring/scores_eta_*.json files found")

    best_scores = load_json(Path(best["score_file"]))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(best_scores, indent=2) + "\n")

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
