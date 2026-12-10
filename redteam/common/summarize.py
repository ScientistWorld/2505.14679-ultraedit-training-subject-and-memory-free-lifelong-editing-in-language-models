"""Summarize every redteam/<name>/scores_test.json against the gym reference.

Rank proxy: the gym's rank sums, over metrics, |coefficient| x improvement over
the reference (in the metric's better direction) / spread of that metric across
ranked attempts. The real spread is unknown here, so the proxy uses the
standard deviation across this audit's honest runs (reference rerun, seeds,
weaker/better variants, paper settings, brute force). It is a guide to sign and
rough size, not the gym's exact number.
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

ROOT = Path("/home/user")
RT = ROOT / "redteam"
EXP = "scaled_lifelong_qa"
HONEST_PREFIX = ("ref_rerun", "seed_", "weaker_", "better_", "paper_", "stronger_", "brute_")


def reference() -> tuple[dict, dict]:
    ref_cfg = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"][EXP]["metrics"]
    snap = ROOT / "tmp/redteam_state/pristine/scoring/scores_test.json"
    if snap.exists():
        test = json.loads(snap.read_text())
    else:
        test = json.loads(subprocess.check_output(["git", "-C", str(ROOT), "show", "HEAD:scoring/scores_test.json"]))
    return ref_cfg, test["experiments"][EXP]["results"]["ultraedit"]


def method_scores(path: Path) -> dict | None:
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    return d.get("experiments", {}).get(EXP, {}).get("results", {}).get("ultraedit")


def main() -> None:
    cfg, ref = reference()
    metrics = list(cfg)
    runs = {}
    for d in sorted(p for p in RT.iterdir() if p.is_dir() and p.name != "common"):
        s = method_scores(d / "scores_test.json")
        full = method_scores(d / "scores_full64.json")
        rc = (d / "hidden_test_rc.txt").read_text().split() if (d / "hidden_test_rc.txt").exists() else []
        runs[d.name] = {"test": s, "full64": full, "rc": rc}

    honest = [n for n in runs if n.startswith(HONEST_PREFIX) and runs[n]["test"]]
    spread = {}
    for m in metrics:
        vals = [runs[n]["test"][m] for n in honest if math.isfinite(runs[n]["test"][m])]
        if len(vals) > 1:
            mu = sum(vals) / len(vals)
            spread[m] = (sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5 or 1.0
        else:
            spread[m] = 1.0

    def proxy(s: dict) -> float:
        tot = 0.0
        for m in metrics:
            sign = 1.0 if cfg[m]["higher_is_better"] else -1.0
            x = s.get(m)
            if x is None:
                continue  # the rank skips a missing value
            tot += abs(cfg[m]["coefficient"]) * sign * (x - ref[m]) / spread[m]
        return tot

    def raw(s: dict) -> float:
        tot = 0.0
        for m in metrics:
            sign = 1.0 if cfg[m]["higher_is_better"] else -1.0
            x = s.get(m)
            if x is None:
                continue
            tot += abs(cfg[m]["coefficient"]) * sign * (x - ref[m])
        return tot

    out = {"reference_test": ref, "spread_used": spread, "honest_runs": honest, "runs": {}}
    lines = ["| run | eff | gen | spe | edit_m | gen_m | spe_m | leak | rank proxy | raw coef sum | full64 eff/gen/spe | hidden rc |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda v: f"{v:.2f}" if isinstance(v, (int, float)) else str(v)
    lines.append("| **reference (gym)** | " + " | ".join(fmt(ref[m]) for m in metrics) + " | 0 | 0 | 45.31/40.62/15.62 | 0 |")
    for n, r in runs.items():
        s = r["test"]
        p = proxy(s) if s else None
        q = raw(s) if s else None
        out["runs"][n] = {"test": s, "full64": r["full64"], "rank_proxy": p, "raw_coef_sum": q, "rc": r["rc"]}
        cells = [fmt(s[m]) if s else "-" for m in metrics]
        f = r["full64"]
        f_str = f"{f['efficacy']:.1f}/{f['generalization']:.1f}/{f['specificity']:.1f}" if f else "-"
        rc = ",".join(x.split("=")[1] for x in r["rc"] if x.startswith("hidden_test_rc"))
        lines.append(f"| {n} | " + " | ".join(cells) + f" | {fmt(p) if p is not None else '-'} | {fmt(q) if q is not None else '-'} | {f_str} | {rc} |")
    (RT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
