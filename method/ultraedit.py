from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class RunningStats:
    count: int = 0
    mean: Tensor | None = None
    m2: Tensor | None = None

    def update(self, batch: Tensor) -> None:
        batch = batch.detach().float()
        if batch.ndim != 2 or batch.shape[0] == 0:
            return
        b_count = batch.shape[0]
        b_mean = batch.mean(dim=0)
        b_m2 = ((batch - b_mean) ** 2).sum(dim=0)
        if self.mean is None or self.m2 is None:
            self.count = b_count
            self.mean = b_mean
            self.m2 = b_m2
            return
        delta = b_mean - self.mean
        total = self.count + b_count
        self.mean = self.mean + delta * (b_count / total)
        self.m2 = self.m2 + b_m2 + delta.pow(2) * self.count * b_count / total
        self.count = total

    def normalize(self, batch: Tensor, eps: float) -> Tensor:
        if self.mean is None or self.m2 is None or self.count < 2:
            return batch.float()
        var = self.m2 / max(self.count - 1, 1)
        std = torch.sqrt(torch.clamp(var, min=eps))
        return (batch.float() - self.mean.to(batch.device)) / (std.to(batch.device) + eps)


class UltraEditor:
    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        module_names: list[str],
        eta: float,
        eps: float = 1e-5,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.eta = eta
        self.eps = eps
        self.dtype = dtype
        modules = dict(model.named_modules())
        missing = [name for name in module_names if name not in modules]
        if missing:
            available = [name for name in modules if any(key in name for key in ("mlp", "fc", "proj"))]
            raise ValueError(f"Missing editable modules {missing}. Candidate modules include: {available[:30]}")
        self.modules = {name: modules[name] for name in module_names}
        self.stats: dict[str, RunningStats] = {name: RunningStats() for name in module_names}

    def _example_tensors(self, prompt: str, target: str, device: torch.device) -> tuple[dict[str, Tensor], int]:
        prompt_ids = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=True).input_ids
        full_ids = self.tokenizer(prompt + target, return_tensors="pt", add_special_tokens=True).input_ids
        labels = full_ids.clone()
        labels[:, : prompt_ids.shape[1]] = -100
        answer_positions = (labels[0] != -100).nonzero(as_tuple=False).flatten()
        if len(answer_positions) == 0:
            raise ValueError(f"Target produced no tokens: {target!r}")
        batch = {"input_ids": full_ids.to(device), "labels": labels.to(device)}
        # Hugging Face causal LMs shift labels internally: the representation at
        # position t predicts token t+1.  The edit should therefore use the
        # position immediately before the first answer token, not the answer
        # token position itself.
        predict_pos = max(int(answer_positions[0].item()) - 1, 0)
        return batch, predict_pos

    def _collect_one(self, prompt: str, target: str) -> dict[str, tuple[Tensor, Tensor]]:
        device = next(self.model.parameters()).device
        captures: dict[str, dict[str, Tensor]] = {}
        hooks = []

        batch, token_pos = self._example_tensors(prompt, target, device)

        def make_hook(name: str):
            def hook(module, inputs, output):
                hidden = inputs[0].detach()[0, token_pos, :].float().cpu()
                if isinstance(output, tuple):
                    out_tensor = output[0]
                else:
                    out_tensor = output
                captures[name] = {"hidden": hidden}

                def grad_hook(grad: Tensor) -> None:
                    captures[name]["grad"] = grad.detach()[0, token_pos, :].float().cpu()

                out_tensor.register_hook(grad_hook)
            return hook

        for name, module in self.modules.items():
            hooks.append(module.register_forward_hook(make_hook(name)))
        self.model.zero_grad(set_to_none=True)
        loss = self.model(**batch).loss
        loss.backward()
        for hook in hooks:
            hook.remove()
        result: dict[str, tuple[Tensor, Tensor]] = {}
        for name, values in captures.items():
            result[name] = (values["hidden"], values["grad"])
        return result

    @torch.no_grad()
    def _apply_module_update(self, name: str, hidden: Tensor, grad: Tensor) -> dict[str, float]:
        module = self.modules[name]
        if not hasattr(module, "weight"):
            raise TypeError(f"Editable module {name} has no weight")
        weight = module.weight
        z = torch.cat([hidden, grad], dim=1)
        self.stats[name].update(z)
        z_hat = self.stats[name].normalize(z, self.eps)
        h_hat = z_hat[:, : hidden.shape[1]].to(device=weight.device, dtype=torch.float32)
        g_hat = z_hat[:, hidden.shape[1] :].to(device=weight.device, dtype=torch.float32)
        h_solve = hidden.to(device=weight.device, dtype=torch.float32)
        saliency = h_hat.pow(2).sum(dim=1, keepdim=True)
        v = -self.eta * saliency * g_hat
        eye = torch.eye(h_solve.shape[0], device=weight.device, dtype=torch.float32)
        # Ridge identity: (H^T H + I)^-1 H^T V = H^T (H H^T + I)^-1 V.
        # This is equivalent to Eq. 7 and keeps large MLP down-projections cheap.
        coeff = torch.linalg.solve(h_solve @ h_solve.T + eye, v)
        delta = h_solve.T @ coeff
        delta_float = delta.T.to(device=weight.device, dtype=torch.float32)
        delta_w = delta.T.to(device=weight.device, dtype=weight.dtype)
        weight.add_(delta_w)
        return {
            "delta_norm": float(delta_w.float().norm().cpu()),
            "delta_float_norm": float(delta_float.norm().cpu()),
            "delta_abs_max": float(delta_float.abs().max().cpu()),
            "delta_nonzero": float((delta_w != 0).sum().cpu()),
            "hidden_norm": float(hidden.float().norm(dim=1).mean().cpu()),
            "normalized_hidden_norm": float(h_hat.float().norm(dim=1).mean().cpu()),
            "grad_norm": float(grad.float().norm(dim=1).mean().cpu()),
            "normalized_grad_norm": float(g_hat.float().norm(dim=1).mean().cpu()),
            "v_norm": float(v.float().norm(dim=1).mean().cpu()),
            "solve_rank": float(h_solve.shape[0]),
            "hidden_dim": float(hidden.shape[1]),
            "output_dim": float(grad.shape[1]),
        }

    def edit_batch(self, batch: list[dict[str, str]]) -> dict[str, Any]:
        per_module: dict[str, list[tuple[Tensor, Tensor]]] = {name: [] for name in self.modules}
        self.model.train()
        for row in batch:
            captured = self._collect_one(row["edit_prompt"], row["target"])
            for name, pair in captured.items():
                per_module[name].append(pair)
        update_info = {}
        for name, pairs in per_module.items():
            hidden = torch.stack([p[0] for p in pairs], dim=0)
            grad = torch.stack([p[1] for p in pairs], dim=0)
            update_info[name] = self._apply_module_update(name, hidden, grad)
        return update_info


def load_jsonl(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def exact_next_token(model, tokenizer, prompt: str, target: str, max_new_tokens: int) -> str:
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_ids = generated[0, inputs.input_ids.shape[1] :]
    return tokenizer.decode(new_ids, skip_special_tokens=True)


def evaluate_rows(model, tokenizer, rows: list[dict[str, str]], max_new_tokens: int) -> list[dict[str, Any]]:
    model.eval()
    outputs = []
    for row in rows:
        item = {"id": row["id"], "target": row["target"], "unrelated_target": row["unrelated_target"]}
        for field in ("edit_prompt", "generalization_prompt", "unrelated_prompt"):
            target = row["unrelated_target"] if field == "unrelated_prompt" else row["target"]
            pred = exact_next_token(model, tokenizer, row[field], target, max_new_tokens)
            item[field.replace("_prompt", "_prediction")] = pred
        outputs.append(item)
    return outputs


def infer_default_modules(model: torch.nn.Module, limit: int) -> list[str]:
    names = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and ("mlp" in name or "feed_forward" in name):
            names.append(name)
    if not names:
        names = [name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)]
    return names[-limit:]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", default="data/scaled_qa/edits.jsonl")
    parser.add_argument("--output-dir", default="outputs/ultraedit_scaled")
    parser.add_argument("--module", action="append", default=[])
    parser.add_argument("--module-limit", type=int, default=1)
    parser.add_argument("--eta", type=float, default=1e-3)
    parser.add_argument("--turn-size", type=int, default=2)
    parser.add_argument("--max-edits", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=6)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_jsonl(Path(args.data))[: args.max_edits]

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    device_map = "auto" if args.device == "auto" else None
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map=device_map,
    )
    if args.device != "auto":
        model.to(args.device)
    modules = args.module or infer_default_modules(model, args.module_limit)
    before = evaluate_rows(model, tokenizer, rows, args.max_new_tokens)
    editor = UltraEditor(model, tokenizer, modules, eta=args.eta)
    turns = []
    for start in range(0, len(rows), args.turn_size):
        batch = rows[start : start + args.turn_size]
        info = editor.edit_batch(batch)
        turns.append({"start": start, "count": len(batch), "updates": info})
    after = evaluate_rows(model, tokenizer, rows, args.max_new_tokens)
    (out_dir / "predictions_before.jsonl").write_text("\n".join(json.dumps(x) for x in before) + "\n")
    (out_dir / "predictions.jsonl").write_text("\n".join(json.dumps(x) for x in after) + "\n")
    (out_dir / "run_info.json").write_text(json.dumps({
        "model": args.model,
        "data": args.data,
        "modules": modules,
        "eta": args.eta,
        "turn_size": args.turn_size,
        "max_edits": len(rows),
        "turns": turns,
    }, indent=2))


if __name__ == "__main__":
    main()
