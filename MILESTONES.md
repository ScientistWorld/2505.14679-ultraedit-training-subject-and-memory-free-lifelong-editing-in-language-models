# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-01 11:36] - method_runs
- Implemented UltraEdit's hidden-state and answer-gradient feature extraction, lifelong running normalization, norm-scaled target direction, and closed-form ridge weight update.
- Verified the method executes end-to-end in compute jobs and writes prediction artifacts for evaluation.
- Continuation job `9c820277-200` ran the real UltraEditBench-subset pipeline successfully, but the improvement was too weak to restore `core_claim`.
- Job `c4a38c59-6d5` improved edited-query efficacy on the cleaner UltraEditBench subset, but did not improve generalization or specificity beyond vanilla.
- Prepared a follow-up sweep over editable down-projection layer choices with constraint-aware selection.

### [2026-06-01 00:00] - core_claim (superseded)
- Ran a compact lifelong factual QA benchmark with edit, paraphrase, and unrelated prompts.
- UltraEdit improved over the vanilla model on efficacy, generalization, and specificity in the artifact-only evaluator.
- Final compact scores: vanilla 12.5 efficacy / 12.5 generalization / 12.5 specificity; UltraEdit 87.5 efficacy / 37.5 generalization / 87.5 specificity.

## Stop Justification
- Continuation audit reset the milestone to `method_runs` because the prior synthetic benchmark was too weak for a reliable core-claim result. A new UltraEditBench-subset job is queued to retest the claim.
