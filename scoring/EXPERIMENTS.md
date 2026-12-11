# Experiment Overview

## ultraeditbench_lifelong_20k

**What it establishes.** Whether a method can keep updating a fixed 1.5B-parameter language
model through a long stream of factual edits and still have all three of these at the end:

- the new answers on the edited questions (efficacy);
- the new answers on rephrasings it never saw (generalization);
- the unrelated facts the model already knew (specificity).

The three are scored together on purpose. Raising efficacy or generalization by overwriting the
model's other knowledge lowers specificity, and below a floor the run fails outright. Being
"lifelong" is also checked: the edits must take effect as they arrive, not only at the end.

**Scale.** 20,000 UltraEditBench edits in turns of 100. This matches the benchmark setting of
the source paper; only the backbone is smaller. A train-side check with a 60,000-edit stream
showed the same ordering between the reference and a fine-tuning baseline.

**Splits.** The visible stream (`data/ultraedit_stream/`) and the hidden stream (`eval/test/`)
are disjoint subsets of UltraEditBench. Both are built the same way and scored by the same
protocol. Hidden paraphrases and unrelated probes are never shown to a method.

**Current numbers (hidden test).**

| | efficacy | generalization | specificity |
|---|---|---|---|
| unedited model | 17.5 | 17.0 | 100 (fails the edit-effect rule) |
| per-turn fine-tuning baseline | 78.8 | 70.9 | 75.7 |
| reference | 81.4 | 70.7 | 89.2 |

On the visible stream the reference scores 81.8 / 74.0 / 88.5 and fine-tuning 79.1 / 72.4 / 75.2.
Hidden paraphrases are sampled more freely than the visible ones, so hidden generalization runs
about 3 points lower than visible for every method.

**What would count as progress.** Raising any metric without lowering the others, by more than
the edit-order noise. That noise is about 0.2 in efficacy, 0.6 in generalization and 0.3 in
specificity on the hidden test. Variants that trade edit strength for retention have measurably
improved the sum, so headroom exists on every metric.
