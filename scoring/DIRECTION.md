# Research Direction

## Research Problem

Lifelong factual model editing: a fixed language model absorbs a long stream of factual updates,
turn by turn, while keeping its answers on paraphrases consistent with the updates and its
unrelated knowledge intact.

## Core Direction

Improve how the model's own weights absorb the edit stream. A better method raises efficacy,
generalization or specificity without lowering the others, at the scale of 20,000 edits in
turns of 100.

## Approach Scope

Within one editor you may change any of these:

- how edit evidence is computed and represented;
- which parameters are edited;
- how updates are constrained, regularized, normalized or accumulated across turns;
- how much compute each turn uses;
- whether extra self-generated training signal is used, such as paraphrases the editor writes
  itself or generic text for preserving knowledge.

The final model must be the base model plus your weight delta.

## Out of Bounds

- Retrieval, prompt prefixes, external memory or a separate model that answers in place of the
  edited weights. Only the weight delta is scored, so these cannot help anyway.
- Switching or modifying the backbone, the probe data, or `eval/`.
- Deferring edits to the end of the stream. Snapshots catch this and the run fails.
- Tuning on the hidden test. Select settings on the visible stream.
