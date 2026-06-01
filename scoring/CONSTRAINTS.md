# Scientist Constraints

## Model

Use `Qwen/Qwen2.5-1.5B-Instruct` from `data/downloads/Qwen2.5-1.5B-Instruct` for the scaled benchmark. The paper studies larger LMs, but this gym fixes a smaller open model so improvements reflect editing methodology rather than a larger backbone.

## Data

Use only `data/ultraeditbench_qa/edits.jsonl` for the scored `scaled_lifelong_qa` experiment. The packaged core-claim-plus reproduction scores the canonical held-out slice selected by `DATA_OFFSET=16` and `MAX_EDITS=16`; earlier core evidence used rows 0-23 and is documented in `PROGRESS.md`. Expansion jobs may use other slices from the same file but must report the offset and row count in `run_info.json`. Do not add external factual QA examples to the scored set or change target answers.

## Evaluation

Use the artifact format consumed by `scripts/evaluate.sh`. Prediction artifacts should contain the top answer selected by conditional likelihood over the benchmark candidate-answer set; evaluation must read predictions from `outputs/<run>/predictions.jsonl` and must not call the editing method.

## Compliance Checklist

- [ ] Model is `Qwen/Qwen2.5-1.5B-Instruct`
- [ ] Scored data comes from `data/ultraeditbench_qa/edits.jsonl` with a documented offset and row count
- [ ] No extra scored examples or modified labels are used
- [ ] `scripts/evaluate.sh` writes `scoring/scores.json` from saved predictions
- [ ] Specificity is reported alongside efficacy and generalization
