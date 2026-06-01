# Experiment Overview

## scaled_lifelong_qa

This experiment evaluates a compact subset of UltraEditBench. A language model receives a sequence of factual answer updates, and the final model is tested on edited prompts, paraphrased equivalent prompts, and unrelated prompts supplied by the benchmark. The purpose is to measure whether a system can improve updated factual behavior without losing locality on unrelated facts.

Current reproduced 24-edit core result: the unedited model scores 25.0 efficacy, 25.0 generalization, and 20.833 specificity; the edited model scores 54.167, 45.833, and 20.833 on the same metrics.

Earlier 16-edit result: the unedited model scored 31.25 efficacy, 31.25 generalization, and 18.75 specificity; the edited model scored 62.5, 56.25, and 25.0.

A 32-edit expansion improved efficacy and generalization but lowered specificity below the unedited model, so it is documented as an unsuccessful expansion rather than the packaged score.

The next expansion run selects a fixed module/eta configuration on rows 0-15 and evaluates that fixed configuration on held-out rows 16-31 to avoid selecting the packaged score on the same rows used for final reporting.
