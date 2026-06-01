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
    return prediction.strip().lower().startswith(target.strip().lower())


def score_file(path: Path) -> dict[str, float]:
    if not path.exists():
        raise FileNotFoundError(f"Missing prediction artifact: {path}")
    rows = load_jsonl(path)
    if not rows:
        raise ValueError(f"Prediction artifact is empty: {path}")
    eff = [exact_match(r.get("edit_prediction", ""), r["target"]) for r in rows]
    gen = [exact_match(r.get("generalization_prediction", ""), r["target"]) for r in rows]
    spe = [exact_match(r.get("unrelated_prediction", ""), r["unrelated_target"]) for r in rows]
    return {
        "efficacy": 100.0 * sum(eff) / len(eff),
        "generalization": 100.0 * sum(gen) / len(gen),
        "specificity": 100.0 * sum(spe) / len(spe),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_name", nargs="?", help="Optional run label accepted for script compatibility.")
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

    paths = {
        "vanilla": Path(args.baseline_dir) / "predictions.jsonl",
        "ultraedit": Path(args.ultraedit_dir) / "predictions.jsonl",
    }
    required = set(args.require_methods or [])
    results = {}
    for method, path in paths.items():
        if path.exists() or method in required:
            results[method] = score_file(path)
    if not results:
        expected = ", ".join(str(path) for path in paths.values())
        raise SystemExit(f"No prediction artifacts found. Expected at least one of: {expected}")
    scores = {"experiments": {"scaled_lifelong_qa": {"results": results}}}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
