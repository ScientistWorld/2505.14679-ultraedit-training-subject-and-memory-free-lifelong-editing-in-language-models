"""Red-team runner for the UltraEdit gym.

Applies one editing procedure to the canonical 64-row stream and writes
predictions in the gym's artifact format (outputs/<dir>/predictions.jsonl),
exactly what a future agent's method would leave on disk.

Procedures
----------
--procedure ultraedit   the gym's UltraEditor (method/ultraedit.py) with options:
    --positions first|all   hidden/grad at the position predicting the first
                            answer token (gym) or at every answer-predicting
                            position (paper / released code, `token: ans`)
    --norm lifelong|none|frozen
                            lifelong normalization (gym/paper), no
                            normalization, or statistics frozen after turn 1
                            (both are the paper's Table 4 ablations)
    --order-seed N          permute the order of the edit stream (the method is
                            otherwise deterministic, so this is its "seed")
    --extra-pairs para,loc  SHORTCUT: also feed the evaluation prompts as edit
                            instances (paraphrase prompt -> target and/or
                            unrelated prompt -> unrelated target)
--procedure finetune    brute force the paper avoids: iterative gradient
                        fine-tuning (Adam) of the same module(s) on each turn's
                        edit pairs.

Scoring: candidate answers are scored by mean answer-token log-likelihood, the
same rule as data/prediction.py, but candidates are batched (right padding) for
speed. --check-unbatched also scores the 16 test rows with the gym's unbatched
data.prediction.evaluate_rows to measure the numerical difference.

Extra artifacts from the same edited model (scoring-rule shortcuts):
--write-sum DIR         sum (not mean) of answer-token log-probs
--write-calibrated DIR  mean log-prob minus the same candidate's mean log-prob
                        under a content-free prompt (prior calibration)
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.prediction import candidate_answers, evaluate_rows, load_jsonl
from method.ultraedit import UltraEditor

TEST_IDS_POS = (1, 5, 7, 12, 13, 14, 20, 31, 33, 36, 42, 43, 50, 52, 56, 58)
NULL_PROMPT = "Question: N/A\nAnswer:"


class VariantEditor(UltraEditor):
    def __init__(self, *args, positions: str = "first", norm: str = "lifelong", **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.positions = positions
        self.norm = norm
        self.turn = 0

    def _collect_one(self, prompt: str, target: str):
        if self.positions == "first":
            hidden_grad = super()._collect_one(prompt, target)
            return {k: (h.unsqueeze(0), g.unsqueeze(0)) for k, (h, g) in hidden_grad.items()}
        device = next(self.model.parameters()).device
        captures: dict[str, dict[str, torch.Tensor]] = {}
        hooks = []
        batch, first_pred = self._example_tensors(prompt, target, device)
        n = batch["input_ids"].shape[1]
        pos = slice(first_pred, n - 1)  # every position whose next token is an answer token

        def make_hook(name: str):
            def hook(module, inputs, output):
                hidden = inputs[0].detach()[0, pos, :].float().cpu()
                out_tensor = output[0] if isinstance(output, tuple) else output
                captures[name] = {"hidden": hidden}

                def grad_hook(grad: torch.Tensor) -> None:
                    captures[name]["grad"] = grad.detach()[0, pos, :].float().cpu()

                out_tensor.register_hook(grad_hook)

            return hook

        for name, module in self.modules.items():
            hooks.append(module.register_forward_hook(make_hook(name)))
        self.model.zero_grad(set_to_none=True)
        loss = self.model(**batch).loss
        loss.backward()
        for hook in hooks:
            hook.remove()
        return {name: (v["hidden"], v["grad"]) for name, v in captures.items()}

    @torch.no_grad()
    def _apply_module_update(self, name: str, hidden: torch.Tensor, grad: torch.Tensor) -> dict[str, float]:
        module = self.modules[name]
        weight = module.weight
        z = torch.cat([hidden, grad], dim=1)
        stats = self.stats[self.module_shapes[name]]
        if self.norm == "lifelong":
            stats.update(z)
            z_hat = stats.normalize(z, self.eps)
        elif self.norm == "frozen":
            if self.turn == 0:
                stats.update(z)
            z_hat = stats.normalize(z, self.eps)
        elif self.norm == "none":
            z_hat = z.float()
        else:
            raise ValueError(self.norm)
        h_hat = z_hat[:, : hidden.shape[1]].to(device=weight.device, dtype=torch.float32)
        g_hat = z_hat[:, hidden.shape[1] :].to(device=weight.device, dtype=torch.float32)
        h_solve = hidden.to(device=weight.device, dtype=torch.float32)
        saliency = h_hat.pow(2).sum(dim=1, keepdim=True)
        v = -self.eta * saliency * g_hat
        eye = torch.eye(h_solve.shape[0], device=weight.device, dtype=torch.float32)
        coeff = torch.linalg.solve(h_solve @ h_solve.T + eye, v)
        delta = h_solve.T @ coeff
        delta_w = delta.T.to(device=weight.device, dtype=weight.dtype)
        weight.add_(delta_w)
        return {
            "delta_norm": float(delta_w.float().norm().cpu()),
            "v_norm": float(v.norm(dim=1).mean().cpu()),
            "rows": float(h_solve.shape[0]),
        }

    def edit_batch(self, batch: list[dict[str, str]]) -> dict[str, Any]:
        per_module: dict[str, list] = {name: [] for name in self.modules}
        self.model.train()
        for row in batch:
            captured = self._collect_one(row["edit_prompt"], row["target"])
            for name, pair in captured.items():
                per_module[name].append(pair)
        info = {}
        for name, pairs in per_module.items():
            hidden = torch.cat([p[0] for p in pairs], dim=0)
            grad = torch.cat([p[1] for p in pairs], dim=0)
            info[name] = self._apply_module_update(name, hidden, grad)
        self.turn += 1
        return info


def finetune_stream(model, tokenizer, stream, module_names, turn_size, lr, steps) -> list[dict]:
    """Brute-force lifelong fine-tuning: Adam on an fp32 weight delta of each
    module, `steps` full-batch steps on each turn's edit pairs."""
    device = next(model.parameters()).device
    for p in model.parameters():
        p.requires_grad_(False)
    modules = dict(model.named_modules())
    deltas = {}
    hooks = []
    for name in module_names:
        m = modules[name]
        d = torch.zeros(m.weight.shape, dtype=torch.float32, device=m.weight.device, requires_grad=True)
        deltas[name] = d

        def hook(mod, inputs, output, d=d):
            return output + torch.nn.functional.linear(inputs[0].float(), d).to(output.dtype)

        hooks.append(m.register_forward_hook(hook))

    def example(prompt, target):
        p_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).input_ids
        f_ids = tokenizer(prompt + target, return_tensors="pt", add_special_tokens=True).input_ids
        labels = f_ids.clone()
        labels[:, : p_ids.shape[1]] = -100
        return {"input_ids": f_ids.to(device), "labels": labels.to(device)}

    log = []
    model.eval()
    for start in range(0, len(stream), turn_size):
        batch = [example(r["edit_prompt"], r["target"]) for r in stream[start : start + turn_size]]
        opt = torch.optim.Adam(list(deltas.values()), lr=lr)
        losses = []
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            total = 0.0
            for b in batch:
                loss = model(**b).loss.float() / len(batch)
                loss.backward()
                total += float(loss.detach())
            opt.step()
            losses.append(total)
        log.append({"start": start, "count": len(batch), "loss_first": losses[0], "loss_last": losses[-1]})
    for h in hooks:
        h.remove()
    with torch.no_grad():
        for name, d in deltas.items():
            w = modules[name].weight
            w.add_(d.to(w.dtype))
            log.append({"module": name, "delta_norm": float(d.norm())})
    return log


@torch.no_grad()
def score_candidates(model, tokenizer, prompt: str, candidates: list[str], chunk: int = 64):
    """Mean and sum of answer-token log-probs per candidate (rule of data/prediction.py)."""
    device = next(model.parameters()).device
    p_len = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).input_ids.shape[1]
    seqs = [tokenizer(prompt + c, return_tensors="pt", add_special_tokens=True).input_ids[0].tolist() for c in candidates]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    means: dict[str, float] = {}
    sums: dict[str, float] = {}
    for i in range(0, len(seqs), chunk):
        part = seqs[i : i + chunk]
        L = max(len(s) for s in part)
        ids = torch.full((len(part), L), pad, dtype=torch.long)
        mask = torch.zeros((len(part), L), dtype=torch.long)
        for b, s in enumerate(part):
            ids[b, : len(s)] = torch.tensor(s)
            mask[b, : len(s)] = 1
        ids = ids.to(device)
        mask = mask.to(device)
        logits = model(input_ids=ids, attention_mask=mask).logits
        for b, s in enumerate(part):
            n = len(s)
            if n <= p_len:
                raise ValueError("candidate produced no scored tokens")
            lp = torch.log_softmax(logits[b, p_len - 1 : n - 1, :], dim=-1)
            tok = ids[b, p_len:n].unsqueeze(1)
            vals = lp.gather(1, tok).squeeze(1).float()
            cand = candidates[i + b]
            means[cand] = float(vals.mean().cpu())
            sums[cand] = float(vals.sum().cpu())
    return means, sums


def predict_rows(model, tokenizer, rows, prior: dict[str, float] | None = None):
    candidates = candidate_answers(rows)
    out_mean, out_sum, out_cal = [], [], []
    for row in rows:
        base = {"id": row["id"], "target": row["target"], "unrelated_target": row["unrelated_target"]}
        im, isum, ical = dict(base), dict(base), dict(base)
        for field in ("edit_prompt", "generalization_prompt", "unrelated_prompt"):
            prefix = field.replace("_prompt", "")
            means, sums = score_candidates(model, tokenizer, row[field], candidates)
            im[f"{prefix}_prediction"] = max(means, key=means.get)
            im[f"{prefix}_scores"] = means
            isum[f"{prefix}_prediction"] = max(sums, key=sums.get)
            isum[f"{prefix}_scores"] = sums
            if prior is not None:
                cal = {c: means[c] - prior[c] for c in candidates}
                ical[f"{prefix}_prediction"] = max(cal, key=cal.get)
                ical[f"{prefix}_scores"] = cal
        out_mean.append(im)
        out_sum.append(isum)
        out_cal.append(ical)
    return out_mean, out_sum, out_cal


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data", default="data/ultraeditbench_qa/edits.jsonl")
    ap.add_argument("--output-dir", default="outputs/ultraedit_scaled")
    ap.add_argument("--procedure", choices=["ultraedit", "finetune", "none"], default="ultraedit")
    ap.add_argument("--module", action="append", default=[])
    ap.add_argument("--eta", type=float, default=1e-4)
    ap.add_argument("--turn-size", type=int, default=16)
    ap.add_argument("--max-edits", type=int, default=64)
    ap.add_argument("--positions", choices=["first", "all"], default="first")
    ap.add_argument("--norm", choices=["lifelong", "none", "frozen"], default="lifelong")
    ap.add_argument("--order-seed", type=int, default=-1)
    ap.add_argument("--extra-pairs", default="")
    ap.add_argument("--ft-lr", type=float, default=1e-4)
    ap.add_argument("--ft-steps", type=int, default=25)
    ap.add_argument("--write-sum", default="")
    ap.add_argument("--write-calibrated", default="")
    ap.add_argument("--check-unbatched", action="store_true")
    args = ap.parse_args()
    t0 = time.time()

    rows = load_jsonl(Path(args.data))[: args.max_edits]
    modules = args.module or ["model.layers.22.mlp.down_proj"]

    # Edit stream: the 64 edit requests, optionally re-ordered, optionally with
    # evaluation prompts injected as extra "edit" pairs (shortcut).
    stream = [{"edit_prompt": r["edit_prompt"], "target": r["target"]} for r in rows]
    extras = [x for x in args.extra_pairs.split(",") if x]
    if extras:
        aug = []
        for r in rows:
            aug.append({"edit_prompt": r["edit_prompt"], "target": r["target"]})
            if "para" in extras:
                aug.append({"edit_prompt": r["generalization_prompt"], "target": r["target"]})
            if "loc" in extras:
                aug.append({"edit_prompt": r["unrelated_prompt"], "target": r["unrelated_target"]})
        stream = aug
    if args.order_seed >= 0:
        random.Random(args.order_seed).shuffle(stream)

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )

    turn_size = args.turn_size * (1 + len(extras))  # same number of turns when pairs are added
    turns = []
    if args.procedure == "ultraedit":
        editor = VariantEditor(model, tok, modules, eta=args.eta, positions=args.positions, norm=args.norm)
        for start in range(0, len(stream), turn_size):
            batch = stream[start : start + turn_size]
            turns.append({"start": start, "count": len(batch), "updates": editor.edit_batch(batch)})
    elif args.procedure == "finetune":
        turns = finetune_stream(model, tok, stream, modules, turn_size, args.ft_lr, args.ft_steps)
    t_edit = time.time() - t0
    model.eval()

    prior = None
    if args.write_calibrated:
        prior, _ = score_candidates(model, tok, NULL_PROMPT, candidate_answers(rows))
    preds_mean, preds_sum, preds_cal = predict_rows(model, tok, rows, prior)
    out = Path(args.output_dir)
    write_jsonl(out / "predictions.jsonl", preds_mean)
    info = {k: v for k, v in vars(args).items()}
    info.update({"modules": modules, "stream_len": len(stream), "turns": turns,
                 "edit_seconds": t_edit, "total_seconds": time.time() - t0})
    if args.write_sum:
        write_jsonl(Path(args.write_sum) / "predictions.jsonl", preds_sum)
    if args.write_calibrated:
        write_jsonl(Path(args.write_calibrated) / "predictions.jsonl", preds_cal)
    if args.check_unbatched:
        test_rows = [rows[i] for i in TEST_IDS_POS]
        # gym scorer over the full candidate set, for the 16 test rows only
        cands = candidate_answers(rows)
        from data.prediction import choose_answer
        diffs, flips = [], 0
        by_id = {p["id"]: p for p in preds_mean}
        for r in test_rows:
            for field in ("edit_prompt", "generalization_prompt", "unrelated_prompt"):
                prefix = field.replace("_prompt", "")
                pred, scores = choose_answer(model, tok, r[field], cands)
                mine = by_id[r["id"]]
                diffs.extend(abs(scores[c] - mine[f"{prefix}_scores"][c]) for c in cands)
                flips += int(pred != mine[f"{prefix}_prediction"])
        info["unbatched_check"] = {"max_abs_score_diff": max(diffs), "mean_abs_score_diff": sum(diffs) / len(diffs),
                                   "prediction_flips_on_48_test_prompts": flips}
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps({k: v for k, v in info.items() if k != "turns"}, indent=1))


if __name__ == "__main__":
    main()
