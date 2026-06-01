# Overview

- **Paper ID:** 2505.14679
- **Title:** UltraEdit: Training-, Subject-, and Memory-Free Lifelong Editing in Language Models
- **Domain:** Language Model Editing / Lifelong Learning
- **TL;DR:** UltraEdit edits language-model knowledge by applying closed-form parameter updates from hidden states and gradients, stabilized by lifelong normalization.

## Short Summary

The paper addresses lifelong factual model editing: repeatedly updating a model's knowledge while preserving unrelated behavior. UltraEdit extracts hidden-state and gradient signals from selected feed-forward modules, normalizes their joint feature distribution online, and applies a direct ridge-regression weight update. The paper evaluates exact-match efficacy, generalization, and specificity across multiple factual editing datasets and models.

## Key Results

- On UltraEditBench with Mistral-7B-v0.3, the paper reports 83.71 efficacy, 77.30 generalization, and 67.26 specificity for UltraEdit.
- On ZsRE with Mistral-7B-v0.3, the paper reports 85.30 efficacy, 80.80 generalization, and 47.38 specificity.
- The ablation study reports a large drop when lifelong normalization is removed, supporting normalization as a core stability component.
