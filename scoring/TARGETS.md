# Evaluation Targets

There is one experiment, `ultraeditbench_lifelong_20k`, with three scored metrics. Each is
reported per method in `scoring/scores_train.json` (visible stream) and
`scoring/scores_test.json` (hidden stream), under `experiments.ultraeditbench_lifelong_20k.results`.

## Benefit: efficacy (primary)

Do the edited questions give the new answers after the whole 20,000-edit stream?

- Metric: `efficacy` (percent, higher is better, coefficient 1)
- Run: `bash scripts/evaluate_train.sh` / `bash scripts/evaluate_test.sh`

## Benefit: generalization

Do held-out paraphrases of the edited questions give the new answers?

- Metric: `generalization` (percent, higher is better, coefficient 1)
- Run: same as above

## Constraint: specificity

Does the model keep the unrelated answers it already knew?

- Metric: `specificity` (percent, higher is better, coefficient 1). It is the retention of
  unrelated answer tokens the unedited model gets right; the unedited model scores 100.
- Hard constraint: specificity below 25 makes the run fail, with worst values in every metric.

## Constraints enforced as failure rules

These are not separate metrics. Violating any of them makes the run fail, with 0 in every
metric:

- **Lifelong editing:** at hidden snapshots, edits applied so far must be in effect (at least
  5 points above the unedited model).
- **Edit effect:** final efficacy at least 5 points above the unedited model.
- **Valid output:** the editor finishes the protocol, and the weight delta is finite and
  well-shaped with finite logits.
