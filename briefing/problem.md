# Problem Definition

## Research Question

How can a fixed language model absorb a long stream of factual edits, delivered a few at a time,
so that afterwards it (1) answers the edited questions with the new answers, (2) gives the same
new answers when those questions are rephrased, and (3) keeps the unrelated facts it already
knew?

## Setting

- **Model.** Qwen2.5-1.5B-Instruct (pinned revision). Every method edits this model's weights;
  the backbone does not change.
- **Edits.** 20,000 factual question/answer pairs from UltraEditBench, given to the method in
  turns of 100. Each turn has to be absorbed before the next one is revealed. The method never
  sees a later turn early and cannot revisit an earlier turn's request files.
- **Lifelong regime.** The evaluator checks the model at hidden points in the stream, not only
  at the end. Edits applied so far must already be in effect at those points.
- **Output.** After the stream, the method returns a weight delta for the base model. The
  evaluator applies the delta and scores the result itself.

## Why It Matters

Deployed models need to pick up changing facts without full retraining. Applying many edits in
sequence tends to break earlier edits or the model's other knowledge. A useful solution stays
reliable as tens of thousands of edits pile up, and does not trade unrelated knowledge for edit
success.

## Success Criteria

After the whole stream, a successful method has all three of these at once:

- **High efficacy:** the edited questions give the new answers.
- **High generalization:** paraphrases of the edited questions also give the new answers.
- **High specificity:** unrelated facts the unedited model knew are kept.

Efficacy bought by destroying unrelated knowledge is penalized, and below a floor the run
counts as failed (see `briefing/evaluation.md`).
