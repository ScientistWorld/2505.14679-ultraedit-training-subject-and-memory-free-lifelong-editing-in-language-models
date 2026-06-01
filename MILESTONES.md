# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-01 13:42] - core_claim
- Job `8e668372-9be` improved efficacy and generalization on held-out rows 16-31 but failed the specificity constraint.
- Preserved the held-out diagnostic separately and restored `scoring/scores.json` to the last constraint-preserving 24-edit core result.

### [2026-06-01 13:15] - core_claim
- Continuation audit confirmed the implementation is the real UltraEdit closed-form editor and current scores are computed from prediction artifacts.
- Tightened evaluation to score against canonical data labels by ID and downgraded the active milestone pending a held-out expansion run.

### [2026-06-01 12:34] - core_claim_plus
- Prior completed job reproduced the core claim on a 24-edit UltraEditBench subset using the implemented UltraEdit closed-form update.
- Current turn tightened evaluator artifact checks and prepared a paper-style Qwen gate/up module sweep for 32 edits.

## Stop Justification
- Not stopping. Current packaged artifacts satisfy `core_claim`; the next job runs a constraint-required held-out sweep to restore or exceed `core_claim_plus`.
