# Train/Test Evaluation Design Notes

- `eval/train/evaluate.py` (visible stream in `data/ultraedit_stream/`) and `eval/test/evaluate.py`
  (hidden stream in `eval/test/*.bin`) implement the same protocol and metrics. They share no
  code and do not import `method/`.
- Both run every `editors/<name>/edit.sh` on disk over the TURN / SNAPSHOT / FINISH line
  protocol, and build `base + delta` from a base copy loaded before any editor runs, checked
  against pinned hashes. Both score with their own teacher-forced token top-1 scorer, applying
  `lm_head` only at answer positions.
- Hidden snapshot turns: train 50 and 150; test 73 and 151.
- Paraphrase probes on both splits are generated from the edit prompt by the base chat model
  with sampling. The visible recipe is `data/paraphrase.py`; the private recipe is
  `eval/test/paraphrase.py`. Edit rows without an accepted paraphrase are skipped.
- Specificity counts the unrelated answer positions the unedited model gets right in two base
  passes, the second using the exact batches used for scoring. The unedited model, or a zero
  delta, therefore scores exactly 100.
- Failure rules and worst values are described in `briefing/evaluation.md`.
- Analysis-only flags (not used for scoring):
  - `--keep-raw` (per-probe results);
  - `--stream-seed` (reshuffled order);
  - train only: `--max-edits`, `--max-unrelated`, `--data-dir`.
