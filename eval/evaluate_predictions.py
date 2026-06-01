from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def exact_match(prediction: str, target: str) -> bool:
    return prediction.strip().lower().startswith(target.strip().lower())


def score_file(path: Path) -> dict[str, float]:
    rows = load_jsonl(path)
    if not rows:
        return {"efficacy": 0.0, "generalization": 0.0, "specificity": 0.0, "n_edits": 0.0}
    eff = [exact_match(r.get("edit_prediction", ""), r["target"]) for r in rows]
    gen = [exact_match(r.get("generalization_prediction", ""), r["target"]) for r in rows]
    spe = [exact_match(r.get("unrelated_prediction", ""), r["unrelated_target"]) for r in rows]
    return {
        "efficacy": 100.0 * sum(eff) / len(eff),
        "generalization": 100.0 * sum(gen) / len(gen),
        "specificity": 100.0 * sum(spe) / len(spe),
        "n_edits": float(len(rows)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ultraedit-dir", default="outputs/ultraedit_scaled")
    parser.add_argument("--baseline-dir", default="outputs/vanilla_scaled")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    results = {}
    baseline_scores = score_file(Path(args.baseline_dir) / "predictions.jsonl")
    ultra_scores = score_file(Path(args.ultraedit_dir) / "predictions.jsonl")
    if ultra_scores["n_edits"] > 0:
        results["ultraedit"] = ultra_scores
    if baseline_scores["n_edits"] > 0 and ultra_scores["n_edits"] == 0:
        results["vanilla"] = baseline_scores
    scores = {"experiments": {"scaled_lifelong_qa": {"results": results}}}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
