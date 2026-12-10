"""Fine-tuning (FT) baseline for lifelong editing.

Each turn runs ``steps`` full-batch Adam steps (fresh optimiser per turn) on
the answer cross-entropy of that turn's edit requests, updating an fp32
weight delta of the chosen modules.  This is the iterative-optimisation
brute force that the paper's closed-form editor is meant to replace.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from method.ultraedit import encode_rows, make_batch


class FineTuneEditor:
    def __init__(self, model, tokenizer, module_names: list[str], lr: float, steps: int, chunk: int = 50) -> None:
        self.model = model.eval()
        self.tok = tokenizer
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        self.lr, self.steps, self.chunk = lr, steps, chunk
        self.device = next(model.parameters()).device
        for p in model.parameters():
            p.requires_grad_(False)
        named = dict(model.named_modules())
        self.D: dict[str, Tensor] = {}
        for n in module_names:
            m = named[n]
            d = torch.zeros(m.weight.shape, dtype=torch.float32, device=self.device, requires_grad=True)
            self.D[n] = d
            m.register_forward_hook(
                lambda mod, inp, out, d=d: out + F.linear(inp[0].float(), d).to(out.dtype)
            )

    def edit_turn(self, rows: list[dict]) -> None:
        pairs = encode_rows(self.tok, rows)
        batches = [make_batch(pairs[i : i + self.chunk], self.pad_id, self.device) for i in range(0, len(pairs), self.chunk)]
        n_tokens = sum(len(a) for _, a in pairs)
        opt = torch.optim.Adam(list(self.D.values()), lr=self.lr)
        for _ in range(self.steps):
            opt.zero_grad(set_to_none=True)
            for ids, att, labels, _ in batches:
                with torch.enable_grad():
                    hidden = self.model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
                    mask = labels != -100
                    logits = self.model.lm_head(hidden[mask]).float()
                    loss = F.cross_entropy(logits, labels[mask], reduction="sum") / n_tokens
                    loss.backward()
            opt.step()

    def delta(self) -> dict[str, Tensor]:
        return {f"{n}.weight": d.detach() for n, d in self.D.items()}
