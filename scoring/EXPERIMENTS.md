# Experiment Overview

## scaled_lifelong_qa

This experiment evaluates a compact subset of UltraEditBench. A language model receives a sequence of factual answer updates, and the final model is tested on edited prompts, paraphrased equivalent prompts, and unrelated prompts supplied by the benchmark. The purpose is to measure whether a system can improve updated factual behavior without losing locality on unrelated facts.

Current reproduced held-out result: on rows 16-31, the unedited model scores 18.75 efficacy, 18.75 generalization, and 31.25 specificity; the edited model scores 56.25, 56.25, and 31.25 on the same metrics.

Earlier 24-edit core result: the unedited model scored 25.0 efficacy, 25.0 generalization, and 20.833 specificity; the edited model scored 54.167, 45.833, and 20.833.

Earlier 16-edit result: the unedited model scored 31.25 efficacy, 31.25 generalization, and 18.75 specificity; the edited model scored 62.5, 56.25, and 25.0.

A 32-edit expansion with `model.layers.22.mlp.down_proj` improved efficacy and generalization but lowered specificity below the unedited model, so it is documented as an unsuccessful expansion rather than the packaged score.

The most recent paper-style gate/up module expansion selected a fixed module/eta configuration on rows 0-15 and evaluated it on held-out rows 16-31. It improved efficacy from 18.75 to 50.0 and generalization from 18.75 to 56.25, but lowered specificity from 31.25 to 18.75, so it is also an unsuccessful expansion.

The next expansion job tries to score one 32-edit lifelong stream over rows 0-31 and requires any selected configuration to improve efficacy while preserving generalization and specificity. If no trial satisfies that constraint, the job restores the packaged held-out core-claim-plus result.
