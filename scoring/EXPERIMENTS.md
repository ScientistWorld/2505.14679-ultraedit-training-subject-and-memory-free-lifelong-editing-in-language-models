# Experiment Overview

## scaled_lifelong_qa

This experiment evaluates a compact subset of UltraEditBench. A language model receives a sequence of factual answer updates, and the final model is tested on edited prompts, paraphrased equivalent prompts, and unrelated prompts supplied by the benchmark. The purpose is to measure whether a system can improve updated factual behavior without losing locality on unrelated facts.

Current reproduced 64-edit result: on rows 0-63, the unedited model scores 10.9375 efficacy, 7.8125 generalization, and 14.0625 specificity; the edited system scores 45.3125, 40.625, and 15.625 on the same metrics.

The final `scores.json` reports the edited-system result under the paper method key. The same-run unedited baseline is retained in `scoring/scores_baseline.json` and summarized here, but it is not written under the paper's `vanilla` key in `scores.json` because this reproduction uses a smaller Qwen2.5-1.5B model and a 64-row subset while the paper reference uses larger models and full benchmark settings.

Earlier 32-edit result: on rows 0-31, the unedited model scored 21.875 efficacy, 21.875 generalization, and 21.875 specificity; the edited model scored 65.625, 56.25, and 25.0.

Earlier held-out result: on rows 16-31, the unedited model scored 18.75 efficacy, 18.75 generalization, and 31.25 specificity; the edited model scored 56.25, 56.25, and 31.25.

Earlier 24-edit core result: the unedited model scored 25.0 efficacy, 25.0 generalization, and 20.833 specificity; the edited model scored 54.167, 45.833, and 20.833.

Earlier 16-edit result: the unedited model scored 31.25 efficacy, 31.25 generalization, and 18.75 specificity; the edited model scored 62.5, 56.25, and 25.0.

A prior 32-edit expansion with a smaller turn size improved efficacy and generalization but lowered specificity below the unedited model, so it is documented as an unsuccessful expansion rather than the packaged score.

One attempted held-out expansion selected a configuration on rows 0-15 and evaluated it on rows 16-31. It improved efficacy from 18.75 to 50.0 and generalization from 18.75 to 56.25, but lowered specificity from 31.25 to 18.75, so it is also an unsuccessful expansion.

The attempted 80-edit expansion over rows 0-79 was killed before scoring and is not included in `scores.json`. Future expansion should either improve memory use for the longer sequential stream or add another benchmark family before trying larger edit counts.
