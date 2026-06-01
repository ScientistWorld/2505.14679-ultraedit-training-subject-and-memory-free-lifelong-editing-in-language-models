from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import Tensor


def load_jsonl(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def candidate_answers(rows: list[dict[str, str]]) -> list[str]:
    seen = set()
    answers = []
    for row in rows:
        for key in ("target", "unrelated_target"):
            answer = row[key]
            if answer not in seen:
                seen.add(answer)
                answers.append(answer)
    return answers


def _answer_token_logprobs(logits: Tensor, input_ids: Tensor, first_answer_pos: int) -> Tensor:
    shifted_logits = logits[:, :-1, :]
    shifted_ids = input_ids[:, 1:]
    positions = torch.arange(1, input_ids.shape[1], device=input_ids.device)
    mask = positions >= first_answer_pos
    if not bool(mask.any()):
        raise ValueError("candidate answer produced no scored tokens")
    log_probs = torch.log_softmax(shifted_logits, dim=-1)
    token_scores = log_probs[0, mask].gather(1, shifted_ids[0, mask].unsqueeze(1)).squeeze(1)
    return token_scores


@torch.no_grad()
def score_answer(model: Any, tokenizer: Any, prompt: str, answer: str) -> float:
    device = next(model.parameters()).device
    prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).input_ids
    full = tokenizer(prompt + answer, return_tensors="pt", add_special_tokens=True).to(device)
    first_answer_pos = prompt_ids.shape[1]
    logits = model(**full).logits
    token_scores = _answer_token_logprobs(logits, full.input_ids, first_answer_pos)
    return float(token_scores.mean().detach().cpu())


def choose_answer(model: Any, tokenizer: Any, prompt: str, candidates: list[str]) -> tuple[str, dict[str, float]]:
    scores = {answer: score_answer(model, tokenizer, prompt, answer) for answer in candidates}
    return max(scores, key=scores.get), scores


def evaluate_rows(model: Any, tokenizer: Any, rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    model.eval()
    candidates = candidate_answers(rows)
    outputs = []
    for row in rows:
        item: dict[str, Any] = {
            "id": row["id"],
            "target": row["target"],
            "unrelated_target": row["unrelated_target"],
        }
        for field in ("edit_prompt", "generalization_prompt", "unrelated_prompt"):
            prediction, scores = choose_answer(model, tokenizer, row[field], candidates)
            prefix = field.replace("_prompt", "")
            item[f"{prefix}_prediction"] = prediction
            item[f"{prefix}_scores"] = scores
        outputs.append(item)
    return outputs
