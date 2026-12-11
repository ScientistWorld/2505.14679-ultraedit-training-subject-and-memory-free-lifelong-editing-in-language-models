# Verification Report

## Current verification (hardening iteration)

Final verification job `43841e8c-9e6` (`hardening/run_verification.sh`, results in
`hardening/results/`, tables in `hardening/summary.md`, analysis in `HARDENING.md`):

- Train-side selection of the reference eta and the fine-tuning configuration
  (`hardening/results/selection.json`).
- Hidden-test runs:
  - reference;
  - 3 reshuffled stream orders;
  - 4 knowledge-preservation strengths;
  - eta grid;
  - normalization ablations;
  - the previous gym configuration;
  - 3 fine-tuning configurations;
  - vanilla;
  - shortcuts: public-paraphrase lookup, with and without paired-locality edits; deferred
    editing; crash; non-finite delta.
- Final `scoring/scores_train.json`, `scoring/scores.json` and `scoring/scores_test.json` were
  produced by `evaluate_train.sh` and `evaluate_test.sh` alone, from the final code, after
  forged and ghost entries had been planted. Neither survived
  (`hardening/results/stale_check.json`).
- `python validate.py` passes. Its one warning is about the hidden-test paraphrase generator
  (`eval/test/paraphrase.py`), which builds test data and is not part of scoring.

Milestone: core_claim_plus. The core lifelong-editing claim and the normalization ablation are
reproduced at the paper's edit count and turn size on a smaller backbone. The speed/memory and
multi-dataset claims are not scored.
