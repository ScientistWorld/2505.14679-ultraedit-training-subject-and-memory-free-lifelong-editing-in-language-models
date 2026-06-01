# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus`. The claimed milestone is justified: the method code implements the paper's closed-form lifelong editing procedure, the reported 64-edit result is derived from saved prediction artifacts, and `python3 validate.py --compare` passes.

## Issues Found

- **Minor**: Top-level `scripts/evaluate.sh` previously omitted scoring metrics that had nonzero coefficients in `scoring/reference.json` (`edit_margin`, `generalization_margin`, `specificity_margin`, and `target_leakage`).
- **Minor**: `scripts/evaluate.sh` was less reusable than the train/test evaluators because it only handled the named vanilla/UltraEdit paths instead of discovering arbitrary prediction directories.
- **Minor**: `scripts/download.sh` regenerated a 32-row UltraEditBench subset while the packaged reproduction and scores use 64 rows.
- **Cosmetic**: Some high-level scoring documentation mentioned a failed internal configuration too specifically for a from-scratch gym reader.
- **Cosmetic**: Generated CUDA cache files and historical job logs were tracked; they are not part of the reusable benchmark.

## Fixes Applied

- Extended `eval/evaluate_predictions.py` so `scripts/evaluate.sh` computes all nonzero-coefficient metrics from prediction artifacts and can discover methods under `outputs/*/predictions.jsonl`.
- Regenerated `scoring/scores.json` and `scoring/scores_baseline.json` from existing artifacts; no method inference or editing was rerun.
- Updated `scripts/download.sh` to prepare the 64-row subset used by the final reproduction, and made the evaluator fail if the requested row count is unavailable.
- Tightened `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, and `scoring/DIRECTION.md` to keep from-scratch-facing guidance method-agnostic or method-safe.
- Added ignore rules for generated job and CUDA cache artifacts and removed tracked generated files from the working tree.
- Verified every URL in `scripts/download.sh` with `curl -I -L --max-time 15`; all returned HTTP 200.

## Final Judgment

This workspace is ready to serve as a research gym. Improve-mode agents have a working implementation and reproducible result to beat. From-scratch agents have method-agnostic problem/evaluation/data files, reusable artifact-based evaluators, and clear constraints that prevent trivial improvements by changing the model, labels, or scored data.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: scaled 64-edit UltraEditBench subset on Qwen2.5-1.5B rather than the paper's full 7B-scale, thousands-to-millions-edit setting.
