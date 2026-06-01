# Scientist Constraints

## Model

Use `Qwen/Qwen2.5-1.5B-Instruct` from `data/downloads/Qwen2.5-1.5B-Instruct` for the scaled benchmark. The paper studies larger LMs, but this gym fixes a smaller open model so improvements reflect editing methodology rather than a larger backbone.

## Data

Use only `data/scaled_qa/edits.jsonl` for the scored `scaled_lifelong_qa` experiment. Do not add external factual QA examples to the scored set or change target answers.

## Evaluation

Use greedy decoding and the artifact format consumed by `scripts/evaluate.sh`. Evaluation must read predictions from `outputs/<run>/predictions.jsonl`; it must not call the editing method.

## Compliance Checklist

- [ ] Model is `Qwen/Qwen2.5-1.5B-Instruct`
- [ ] Scored data is exactly `data/scaled_qa/edits.jsonl`
- [ ] No extra scored examples or modified labels are used
- [ ] `scripts/evaluate.sh` writes `scoring/scores.json` from saved predictions
- [ ] Specificity is reported alongside efficacy and generalization
