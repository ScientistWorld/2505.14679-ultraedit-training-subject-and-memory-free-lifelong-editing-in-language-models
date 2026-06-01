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
