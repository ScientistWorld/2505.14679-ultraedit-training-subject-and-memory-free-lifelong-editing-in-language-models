# Train/Test Evaluation Design Notes

## Checked

- Read `eval/train/evaluate.py` and `eval/test/evaluate.py` side by side for copy-paste mistakes, output paths, slice markers, and method discovery.
- Checked `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` with `bash -n`.
- Grepped for train/test cross-imports, hardcoded `METHOD_NAME` defaults, forbidden paper-agreement metric names, and premature `scoring/scores_{train,test}.json` files.
- Confirmed both slices read method prediction artifacts from `outputs/*/predictions.jsonl` instead of importing or rerunning `method/`.

## Changed

- Added candidate-score margin metrics to both train and test slices:
  - `edit_margin`
  - `generalization_margin`
  - `specificity_margin`
- Added `target_leakage`, a lower-is-better metric that catches degenerate methods that copy edit targets into unrelated contexts or unrelated targets into edited contexts.
- Updated `scoring/reference.json` so every active metric has `higher_is_better`, `coefficient`, and `description`.
- Tightened both evaluation shell scripts with `set -euo pipefail`.

## Fixed Patterns

- The original split only measured exact-match strings, so a future method could overfit visible answer text while leaving candidate scores incoherent. Margin metrics now require the target answer to be preferred over distractors in the artifact's score distribution.
- `reference.json` was missing required descriptions for active metrics.

## Runtime Concerns For Next Iteration

- The new margin metrics require `edit_scores`, `generalization_scores`, and `unrelated_scores` in every prediction row. This matches the current `data.prediction` artifact contract, but a future method that emits only answer strings will now fail evaluation until it follows the same contract.
- The train/test split is still a deterministic partition of the tracked UltraEditBench subset. Hidden `eval/test/` keeps the odd-index scoring rule out of the visible slice, but the underlying data file is visible; a method that memorizes every row in the local data file remains a residual shortcut risk.
- I did not run evaluators or compute scores in this pass, per the stage instructions.
