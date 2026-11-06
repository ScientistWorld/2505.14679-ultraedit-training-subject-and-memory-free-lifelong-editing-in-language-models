# UltraEdit: Training-, Subject-, and Memory-Free Lifelong Editing in Language Models

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2505.14679"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2505.14679-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2505.14679](https://arxiv.org/abs/2505.14679) |
|:---|:---|
| **Domain** | Language Model Editing / Lifelong Learning |
| **TL;DR** | UltraEdit edits language-model knowledge by applying closed-form parameter updates from hidden states and gradients, stabilized by lifelong normalization. |

## Summary

The paper addresses lifelong factual model editing: repeatedly updating a model's knowledge while preserving unrelated behavior. UltraEdit extracts hidden-state and gradient signals from selected feed-forward modules, normalizes their joint feature distribution online, and applies a direct ridge-regression weight update. The paper evaluates exact-match efficacy, generalization, and specificity across multiple factual editing datasets and models.

## Problem

How can a language model be updated over a stream of factual edits so that it answers the edited facts correctly, transfers those edits to equivalent paraphrases, and preserves behavior on unrelated facts?

## The paper's method

UltraEdit is a training-free, subject-free, and memory-free lifelong model editing method for language models. It computes direct parameter shifts from hidden states and answer-loss gradients, then stabilizes repeated edits with online feature normalization.

## Key results of the paper

- On UltraEditBench with Mistral-7B-v0.3, the paper reports 83.71 efficacy, 77.30 generalization, and 67.26 specificity for UltraEdit.
- On ZsRE with Mistral-7B-v0.3, the paper reports 85.30 efficacy, 80.80 generalization, and 47.38 specificity.
- The ablation study reports a large drop when lifelong normalization is removed, supporting normalization as a core stability component.

## Run it

```bash
pip install sciworld
sw research 2505.14679 --mode innovate --agent claude-code
sw evaluate 2505.14679
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

