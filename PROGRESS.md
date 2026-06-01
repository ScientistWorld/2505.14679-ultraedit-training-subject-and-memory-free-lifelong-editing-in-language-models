# Progress

## What Works

Implemented a scaled UltraEdit reproduction environment. The method code follows the paper's core computation: forward hooks capture module hidden states, backward hooks capture answer-loss gradients, concatenated features update running normalization statistics, normalized features form a norm-scaled target direction, and a closed-form ridge update is applied to editable module weights.

The reusable evaluator reads saved prediction artifacts and computes efficacy, generalization, and specificity without importing `method/`.

## Results

Job `28552b6c-6ac` failed before running model code because the CUDA container exposes `python3` but not `python`. Runtime scripts have been updated to use `python3`.

Job `f9f3ed43-8b7` completed the baseline, method, and evaluator, but both vanilla and UltraEdit scored 0.0 on efficacy, generalization, and specificity. The method artifact showed every edit update had `delta_norm = 0.0`, so no milestone above `none` is justified from that run.

The failure exposed two implementation issues now fixed:
- The hook position was aligned to the last answer token, but Hugging Face causal LMs shift labels internally, so that representation predicts the next token rather than the first target token. The method now edits the position immediately before the first target token.
- The scaled run used multi-token synthetic codes and a very small edit coefficient, which made the half-precision update vanish. The scaled QA set now uses compact one-word targets and the scaled default `eta` is 10.0.

## Remaining

Rerun the GPU job and inspect scores. If the scaled run supports the core claim, update milestones to `core_claim`; otherwise tune the scaled hyperparameters or module choice while preserving the paper algorithm.

## Issues

Full paper settings use 6B-8B models and 20K to 2M edits, which are too large for the first smoke job. The current experiment fixes a smaller 1.5B Qwen model and a compact factual-editing dataset.

The first compute submission exposed a container command mismatch (`python` missing). This has been fixed by using `python3` in job-facing scripts.

## Deviations from Paper

- **Model scale**: the paper reports GPT-J, Mistral-7B, LLaMA-3-8B, Qwen2.5-7B, Phi-4-14B, and Gemma-3-27B. This reproduction starts with Qwen2.5-1.5B-Instruct to fit a short single-GPU job.
- **Dataset scale**: the paper uses ZsRE, FEVER, WikiBigEdit, UnKE, and UltraEditBench with thousands to millions of edits. This reproduction uses a tracked compact factual QA set with the same edit/paraphrase/unrelated structure.
- **Target form**: the paper's benchmarks contain natural factual answers. The compact QA set uses short one-word marker assignments so the single-token scaled test can expose whether the editor changes the model's first generated answer token.
- **Hyperparameter scale**: the paper uses `eta = 1e-6`. The scaled run defaults to `eta = 10.0` because the smaller model, tiny edit batch, and fp16 execution need a stronger update to produce measurable behavior.
