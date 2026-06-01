# Evaluation

## Metrics

- **Efficacy**: percentage of edited queries whose top-scoring candidate answer exactly matches the target answer.
- **Generalization**: percentage of equivalent paraphrase queries whose top-scoring candidate answer exactly matches the same target answer.
- **Specificity**: percentage of unrelated queries whose top-scoring candidate answer still matches their unrelated target answer.
Higher is better for all metrics. Specificity is the key constraint metric: improving edited-query accuracy by broadly damaging unrelated facts should not score well. The compact run records the number of edits in each method's `run_info.json`; it is not scored against the paper's 20K-edit reference because this reproduction intentionally scales the resource level down.

## Baselines and Targets

The paper reports exact-match results on large factual editing benchmarks. The compact reference target in `scoring/reference.json` uses the UltraEditBench Mistral-7B-v0.3 result from Table 3 as the proposed-method target and the corresponding pre-edited Mistral-7B-v0.3 inference result from Table 5 as the vanilla baseline.

## Evaluation Protocol

Evaluation is performed only after all editing turns are complete. The method and baseline scripts write `outputs/*/predictions.jsonl` by taking the argmax answer likelihood over the compact UltraEditBench subset's candidate answers, a deterministic scaled proxy for exact-match answer generation. The evaluator reads those prediction artifacts; it does not import the proposed method or rerun editing.
