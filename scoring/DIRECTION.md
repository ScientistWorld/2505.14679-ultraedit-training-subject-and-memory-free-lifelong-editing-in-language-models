# Research Direction

## Research Problem

This benchmark is about lifelong factual model editing for language models: applying a stream of knowledge updates while keeping the model useful on equivalent and unrelated prompts.

## Core Direction

Work in this gym should improve parameter-space lifelong editing: the model's own weights should absorb a stream of factual updates while retaining useful behavior on paraphrased and unrelated prompts. Improvements should stay within this problem family rather than replacing editing with retrieval, prompt stuffing, or a separate memorization system.

## Approach Scope

Scientist agents may change the way edit evidence is represented, constrained, regularized, batched, or applied as parameter updates, as long as the final scored system actually edits the fixed model.

## Out of Bounds

- Using retrieval, lookup tables, prompt prefixes, or external memory to answer edited facts instead of editing model parameters.
- Training a separate model to map prompts to answers for this benchmark.
- Switching to a larger or different backbone for scored results.
- Evaluating on a changed dataset while reporting it as the scored benchmark.
