# Progress

## What Works

Implemented a scaled UltraEdit reproduction environment. The method code follows the paper's core computation: forward hooks capture module hidden states, backward hooks capture answer-loss gradients, concatenated features update running normalization statistics, normalized features form a norm-scaled target direction, and a closed-form ridge update is applied to editable module weights.

The reusable evaluator reads saved prediction artifacts and computes efficacy, generalization, and specificity without importing `method/`.

## Results

Job `28552b6c-6ac` failed before running model code because the CUDA container exposes `python3` but not `python`. Runtime scripts have been updated to use `python3`.

## Remaining

Rerun the GPU job and inspect scores. If the scaled run supports the core claim, update milestones to `core_claim`; otherwise tune the scaled hyperparameters or module choice while preserving the paper algorithm.

## Issues

Full paper settings use 6B-8B models and 20K to 2M edits, which are too large for the first smoke job. The current experiment fixes a smaller 1.5B Qwen model and a compact factual-editing dataset.

The first compute submission exposed a container command mismatch (`python` missing). This has been fixed by using `python3` in job-facing scripts.

## Deviations from Paper

- **Model scale**: the paper reports GPT-J, Mistral-7B, LLaMA-3-8B, Qwen2.5-7B, Phi-4-14B, and Gemma-3-27B. This reproduction starts with Qwen2.5-1.5B-Instruct to fit a short single-GPU job.
- **Dataset scale**: the paper uses ZsRE, FEVER, WikiBigEdit, UnKE, and UltraEditBench with thousands to millions of edits. This reproduction uses a tracked compact factual QA set with the same edit/paraphrase/unrelated structure.
- **Hyperparameter scale**: the paper uses `eta = 1e-6`. The scaled run defaults to `eta = 1e-3` because the smaller model and tiny edit batch need a stronger update to produce measurable behavior.
