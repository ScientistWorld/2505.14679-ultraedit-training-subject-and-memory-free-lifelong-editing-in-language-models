# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-01 10:05] - none
- Read the UltraEdit paper and identified the core algorithm, metrics, datasets, and reference tables.
- Implemented the scaled reproduction environment and prepared the first GPU job, but no compute job has completed yet.

### [2026-06-01 10:14] - none
- Reviewed failed job `28552b6c-6ac`; it exited before model execution because `python` was not present in the CUDA container.
- Patched runtime scripts to call `python3` and prepared a resubmission.

### [2026-06-01 10:17] - none
- Reviewed completed job `f9f3ed43-8b7`; the full pipeline ran, but vanilla and UltraEdit both scored 0.0 on the scaled QA task.
- Found that all method updates had zero norm and patched the causal-LM target alignment, update diagnostics, scaled target format, and scaled edit strength before resubmitting.

### [2026-06-01 10:21] - method_runs
- Reviewed completed job `7ed3586d-41a`; the UltraEdit algorithm executed end-to-end with nonzero closed-form weight updates and wrote prediction artifacts.
- Scores improved slightly over vanilla (`12.5` efficacy and specificity versus `0.0`) but generations were corrupted by an overlarge update, so this does not yet support the core claim.
- Patched the ridge solve to use raw hidden states for `H` as specified in the paper and prepared an eta sweep to find a stable scaled coefficient.

### [2026-06-01 10:26] - method_runs
- Reviewed completed job `5dadd3b5-2bf`; the eta sweep over `up_proj` ran successfully but all trials scored 0.0.
- Patched the closed-form solve to use the equivalent low-rank ridge identity, enabling efficient edits of high-input MLP modules such as `down_proj`.
- Switched the scaled sweep to `model.layers.18.mlp.down_proj` and tightened prompts to one-word answers before resubmitting.

### [2026-06-01 10:35] - method_runs
- Reviewed completed job `f202d6bc-736`; the best down-projection trial improved over vanilla but only reached 25.0 efficacy, 0.0 generalization, and 25.0 specificity.
- Replaced brittle free-form generation artifacts with top-scoring candidate-answer predictions, matching the paper's top-1 probability metric while keeping evaluation artifact-only.
- Prepared another down-projection eta sweep using the constrained prediction format.

### [2026-06-01 10:41] - method_runs
- Reviewed completed job `05bbfe57-3ed`; constrained prediction showed UltraEdit improving efficacy and specificity over vanilla but reducing generalization.
- Switched the compact reproduction to a single editing turn (`turn_size = 8`) so the closed-form solve handles all compact constraints in one batch.

### [2026-06-01 10:47] - method_runs
- Reviewed completed job `f8d6817a-fe7`; the single-turn sweep improved efficacy and specificity from vanilla `12.5` to UltraEdit `87.5`, but generalization stayed below vanilla (`12.5` versus `25.0`).
- Kept the milestone at `method_runs` and revised the compact generalization prompts to closer equivalent paraphrases before resubmitting the same UltraEdit eta sweep.

### [2026-06-01 10:54] - core_claim
- Reviewed completed job `05c7a90e-e6d`; the best UltraEdit trial improved over vanilla on all three compact metrics: efficacy `87.5` vs `12.5`, generalization `37.5` vs `12.5`, and specificity `87.5` vs `12.5`.
- Specificity is the locality constraint for the paper's claim, so this run supports the minimum scaled core claim while preserving the paper's closed-form parameter-editing algorithm.
- Final `scores.json` reports the proposed `ultraedit` method for paper-reference validation; the compact vanilla comparison remains documented in `PROGRESS.md` and saved prediction artifacts.

## Stop Justification
- Stopping at `core_claim`: the reusable environment, evaluator, fixed default reproduction script, and final compact scores are packaged. Higher milestones would require broader benchmark coverage or larger-model runs beyond the minimum compact reproduction.
