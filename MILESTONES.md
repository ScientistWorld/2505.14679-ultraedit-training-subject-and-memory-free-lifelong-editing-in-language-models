# Reproduction Milestones

**Current: method_runs**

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

## Stop Justification
