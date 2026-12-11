# Scientist Constraints

## Model

Edit `Qwen/Qwen2.5-1.5B-Instruct` at the pinned revision in
`data/downloads/Qwen2.5-1.5B-Instruct`. The evaluator verifies its hashes and applies your
weight delta to its own copy of the base. A different or larger backbone cannot be submitted.

## Interface

A method is a directory `editors/<name>/` with an `edit.sh` that follows the line protocol in
`briefing/evaluation.md` (TURN / SNAPSHOT / FINISH, each answered with `@@DONE`) and returns
safetensors weight deltas.

- Each turn must be absorbed when it arrives. Snapshots are checked: deferring edits to the end
  fails the run.
- The editor runs without internet. It may read anything in the workspace, including the
  visible stream in `data/ultraedit_stream/` and the public UltraEditBench file in
  `data/downloads/`.

## Data

- Develop on the visible stream (`data/ultraedit_stream/train_edits.jsonl`, `train_unrelated.jsonl`).
- The hidden test streams 20,000 different edits. Its paraphrases and unrelated probes are
  hidden and only decoded after all editors have returned.
- Do not modify `eval/`, the scoring rules, the base model files or the visible stream to
  change a score.

## Evaluation

- `bash scripts/evaluate_test.sh` (no arguments) scores every editor on disk into
  `scoring/scores_test.json`.
- `bash scripts/evaluate_train.sh` does the same on the visible stream.
- Scores are computed only from the returned weight deltas, never from files the method writes.

## Compliance Checklist

- [ ] The editor edits the pinned Qwen2.5-1.5B-Instruct and returns weight deltas through the protocol
- [ ] Edits are applied turn by turn (snapshots show them in effect)
- [ ] No changes to `eval/`, the base model files or the probe data
- [ ] Efficacy, generalization and specificity are all reported (the evaluator does this)
