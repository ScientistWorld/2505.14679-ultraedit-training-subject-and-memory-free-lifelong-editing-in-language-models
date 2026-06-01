# Experiment Overview

## scaled_lifelong_qa

This experiment evaluates a compact subset of UltraEditBench. A language model receives a sequence of factual answer updates, and the final model is tested on edited prompts, paraphrased equivalent prompts, and unrelated prompts supplied by the benchmark. The purpose is to measure whether a system can improve updated factual behavior without losing locality on unrelated facts.

Current reproduced 16-edit result: the unedited model scores 31.25 efficacy, 31.25 generalization, and 18.75 specificity; the edited model scores 62.5, 56.25, and 25.0 on the same metrics.

A 32-edit expansion improved efficacy and generalization but lowered specificity below the unedited model, so it is documented as an unsuccessful expansion rather than the packaged score.
