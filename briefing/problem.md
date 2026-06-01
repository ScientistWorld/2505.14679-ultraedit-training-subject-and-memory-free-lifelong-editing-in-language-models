# Problem Definition

## Research Question

How can a language model be updated over a stream of factual edits so that it answers the edited facts correctly, transfers those edits to equivalent paraphrases, and preserves behavior on unrelated facts?

## Why It Matters

Real deployments need models to absorb changing knowledge without expensive retraining and without damaging existing capabilities. A useful solution must remain reliable as edits accumulate over many turns.

## Success Criteria

A successful system should achieve high exact-match accuracy on edited queries, high exact-match accuracy on paraphrased equivalent queries, and high exact-match accuracy on unrelated queries after all editing turns are complete. It should also keep the editing process scalable enough to apply repeated batches of edits.
