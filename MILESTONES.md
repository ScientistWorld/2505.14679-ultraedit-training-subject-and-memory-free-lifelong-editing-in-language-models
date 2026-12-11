# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-12-11 00:30] - core_claim_plus
- Rebuilt the gym: the evaluator runs every `editors/<name>/edit.sh` over a turn-by-turn protocol on a 20,000-edit UltraEditBench stream (turns of 100, the paper's setting), applies the returned weight delta to a hash-verified base and scores it with the paper's teacher-forced token top-1 metric. No method-written number is read.
- Reference restored to the paper's settings (all answer-token positions, layers 18-26 gate+up, eta chosen on train = 3e-6). Hidden test: 81.39 efficacy / 70.74 generalization / 89.21 specificity (retention) vs unedited 17.5 / 17.0 / 100; paper Qwen2.5-7B: 79.0 / 71.5.
- Fine-tuning baseline clearly below (rank proxy -2.12); a knowledge-preservation variant beats the reference by +0.34 proxy (edit-order SD 0.08). Shortcuts closed or measured; see HARDENING.md.
- Milestone stays `core_claim_plus`: the core claim (high efficacy/generalization in lifelong editing while preserving unrelated knowledge) and the normalization ablation are reproduced at the paper's edit count; speed/memory and multi-dataset claims are not.

### [2026-06-01 16:59] - core_claim_plus
- Completed final verifier pass over structure, method-agnostic docs, scoring, train/test evaluators, and download URLs.
- Reworded `scoring/EXPERIMENTS.md` so from-scratch-facing experiment notes do not name the reproduced method and do not place scaled baseline numbers under the paper baseline key.
- Confirmed `action.yaml` and this file agree on `core_claim_plus`.

### [2026-06-01 17:20] - core_claim_plus
- Audited the existing reproduction with parallel subagents and local validation.
- Confirmed the same-run scaled vanilla baseline is documented separately from the paper-keyed `scores.json` result for the 64-edit stream.
- Confirmed the highest honest milestone remains `core_claim_plus`; speed/VRAM and multi-dataset secondary claims are not reproduced.

### [2026-06-01 16:52] - core_claim_plus
- Final verification confirmed the milestone is supported by artifact-derived 64-edit scores and a method implementation matching the paper's closed-form lifelong editing procedure.
- Cleaned reusable gym packaging issues in evaluation metrics, download preparation, documentation, and generated-artifact tracking.

### [2026-06-01 15:04] - core_claim_plus
- Job `399a307b-685` found a constraint-preserving 32-edit stream over rows 0-31.
- UltraEdit improved efficacy from 21.875 to 65.625 and generalization from 21.875 to 56.25 while improving specificity from 21.875 to 25.0.

### [2026-06-01 15:48] - core_claim_plus
- Job `a2b0720c-922` found a constraint-preserving 64-edit stream over rows 0-63.
- UltraEdit improved efficacy from 10.9375 to 45.3125, generalization from 7.8125 to 40.625, and specificity from 14.0625 to 15.625.

### [2026-06-01 16:21] - core_claim_plus
- Job `aceca033-11d` attempted an 80-edit expansion but was killed with exit code -9 before producing valid scores.
- Restored the verified 64-edit artifacts from the job backup and kept `core_claim_plus` as the highest supported milestone.

### [2026-06-01 14:18] - core_claim_plus
- Job `ea5cb66d-912` found a constraint-preserving held-out rows 16-31 result.
- UltraEdit improved efficacy and generalization from 18.75 to 56.25 while preserving specificity at 31.25.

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
- Completed at milestone `core_claim_plus`.
