# Research Direction

## Research Problem

This benchmark is about lifelong factual model editing for language models: applying a stream of knowledge updates while keeping the model useful on equivalent and unrelated prompts.

## Core Contribution

The paper's contribution is direct parameter editing from internal model signals without training a separate editor, relying on stable update computation across editing turns. Work in this gym should improve that style of parameter-space editing rather than replacing it with retrieval, prompt stuffing, or a separate memorization system.

## Approach Scope

Scientist agents may change how internal signals are selected, normalized, combined, regularized, or applied to model parameters. They may change editable module selection, update scaling, numerical solvers, batching, or stability controls as long as the model itself is actually edited.

## Out of Bounds

- Using retrieval, lookup tables, prompt prefixes, or external memory to answer edited facts instead of editing model parameters.
- Training a separate model to map prompts to answers for this benchmark.
- Switching to a larger or different backbone for scored results.
- Evaluating on a changed dataset while reporting it as the scored benchmark.
