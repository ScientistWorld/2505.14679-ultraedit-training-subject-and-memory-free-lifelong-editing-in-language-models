# Evaluation Targets

## Primary: scaled_lifelong_qa

Tests whether a post-edit language model answers UltraEditBench factual QA prompts correctly after all editing turns.

- **Metric**: efficacy (higher is better)
- **How to run**: `bash scripts/reproduce.sh`, then `bash scripts/evaluate.sh`

## Constraint: scaled_lifelong_qa

Tests whether the same post-edit model preserves answers on UltraEditBench unrelated factual QA prompts.

- **Metric**: specificity (higher is better)
- **How to run**: `bash scripts/reproduce.sh`, then `bash scripts/evaluate.sh`

## Transfer: scaled_lifelong_qa

Tests whether edited facts transfer to equivalent paraphrased prompts.

- **Metric**: generalization (higher is better)
- **How to run**: `bash scripts/reproduce.sh`, then `bash scripts/evaluate.sh`

## Supporting Candidate-Ranking Metrics

The exact-match metrics above are the main targets. The evaluator also reports candidate-score margins for edited, paraphrased, and unrelated prompts, plus target leakage. These supporting metrics reward confident correct rankings and penalize updates that push unrelated answers toward the edited target.
