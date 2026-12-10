"""UltraEdit: training-, subject- and memory-free lifelong editing (Gu et al.).

Faithful to Algorithm 1 / Eqs. 1-7 of the paper and to the released code
(github.com/XiaojieGu/UltraEdit, ``editor/ultraedit.py``, ``token: ans``):

* For every edit request (x, y) a forward pass records, at each editable
  module, the module input h (hidden state) and a backward pass on the
  answer cross-entropy records the gradient of the loss with respect to the
  module output (grad y), both at every position that predicts an answer
  token (the unmasked label positions).
* z = [h || grad y].  Lifelong normalisation keeps running mean / std of z
  over every feature seen so far (Eqs. 1-3), one statistic per module shape,
  shared by all modules of that shape as in the released code; the current
  turn's features are added before they are normalised.
* z_hat = (z - mu) / (sigma + eps) is split into [h~ || v~] and the update
  direction is v = -eta * ||h~||^2 * v~ (Eq. 5).
* Delta = (H^T H + I)^-1 H^T V with the *unnormalised* hidden states H
  (Eq. 7); W <- W + Delta^T.

Options exist only to run the paper's ablations (``norm``: none / frozen;
Table 4) and the gym's earlier simplified setting (``positions='first'``).
``preserve_lambda`` adds an explicit key-covariance term (an experimental
variant, not the paper's method; 0 disables it).
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

EPS = float(torch.finfo(torch.float32).eps)

MODULE_PRESETS = {
    # Paper Table 10, Qwen2.5-7B-Instruct on UltraEditBench: layers 18-26 gate_proj + up_proj.
    # Qwen2.5-1.5B-Instruct has the same depth (28 layers), so the indices carry over.
    "qwen2.5-paper": [f"model.layers.{i}.mlp.gate_proj" for i in range(18, 27)]
    + [f"model.layers.{i}.mlp.up_proj" for i in range(18, 27)],
    # The gym's earlier simplified setting (single down-projection).
    "l22-down": ["model.layers.22.mlp.down_proj"],
}


def resolve_modules(spec: str) -> list[str]:
    if spec in MODULE_PRESETS:
        return list(MODULE_PRESETS[spec])
    return [s for s in spec.split(",") if s]


def encode_rows(tokenizer, rows: list[dict]) -> list[tuple[list[int], list[int]]]:
    out = []
    for r in rows:
        p = tokenizer(r["prompt"], add_special_tokens=True)["input_ids"]
        a = tokenizer(r["target"], add_special_tokens=False)["input_ids"]
        if not p or not a:
            raise ValueError(f"empty prompt/target tokens for row {r.get('id')}")
        out.append((list(p), list(a)))
    return out


def make_batch(pairs, pad_id: int, device, positions: str = "all"):
    """Inputs = prompt + answer[:-1]; labels at the positions that predict answer tokens."""
    seqs = [p + a[:-1] for p, a in pairs]
    B, L = len(seqs), max(len(s) for s in seqs)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    att = torch.zeros((B, L), dtype=torch.long)
    labels = torch.full((B, L), -100, dtype=torch.long)
    sel = torch.zeros((B, L), dtype=torch.bool)
    for b, ((p, a), s) in enumerate(zip(pairs, seqs)):
        ids[b, : len(s)] = torch.tensor(s)
        att[b, : len(s)] = 1
        start = len(p) - 1
        labels[b, start : start + len(a)] = torch.tensor(a)
        if positions == "first":
            sel[b, start] = True
        else:
            sel[b, start : start + len(a)] = True
    return ids.to(device), att.to(device), labels.to(device), sel.to(device)


class LifelongNormalizer:
    """Running mean / std over editing features (paper Eqs. 1-3)."""

    def __init__(self) -> None:
        self.n = 0
        self.mean: Tensor | None = None
        self.m2: Tensor | None = None

    def update(self, x: Tensor) -> None:
        m = x.shape[0]
        if m == 0:
            return
        x = x.double()
        bmean = x.mean(0)
        bm2 = ((x - bmean) ** 2).sum(0)
        if self.n == 0:
            self.mean, self.m2, self.n = bmean, bm2, m
            return
        delta = bmean - self.mean
        total = self.n + m
        self.mean = self.mean + delta * (m / total)
        self.m2 = self.m2 + bm2 + delta.pow(2) * (self.n * m / total)
        self.n = total

    def normalize(self, x: Tensor) -> Tensor:
        std = torch.sqrt(self.m2 / (self.n - 1 + EPS))
        return (x - self.mean.float()) / (std.float() + EPS)


class UltraEditor:
    def __init__(
        self,
        model,
        tokenizer,
        module_names: list[str],
        eta: float,
        norm: str = "lifelong",
        positions: str = "all",
        chunk: int = 50,
        preserve_lambda: float = 0.0,
        preserve_rows: list[dict] | None = None,
    ) -> None:
        if norm not in ("lifelong", "frozen", "none"):
            raise ValueError(norm)
        self.model = model.eval()
        self.tok = tokenizer
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        self.eta, self.norm, self.positions, self.chunk = eta, norm, positions, chunk
        self.device = next(model.parameters()).device
        for p in model.parameters():
            p.requires_grad_(False)
        named = dict(model.named_modules())
        missing = [n for n in module_names if n not in named]
        if missing:
            raise ValueError(f"unknown modules {missing}")
        self.modules = {n: named[n] for n in module_names}
        for m in self.modules.values():
            m.weight.requires_grad_(True)
        self.base = {n: m.weight.detach().float().clone() for n, m in self.modules.items()}
        self.cum = {n: torch.zeros_like(w) for n, w in self.base.items()}
        self.shape = {n: tuple(m.weight.shape) for n, m in self.modules.items()}  # (d_out, d_in)
        self.normalizers = {s: LifelongNormalizer() for s in set(self.shape.values())}
        self.turn = 0
        self.preserve_lambda = preserve_lambda
        self.C0 = self._key_covariance(preserve_rows) if preserve_lambda > 0 else None

    # ---- feature extraction -------------------------------------------------
    def _collect(self, pairs) -> dict[str, tuple[Tensor, Tensor]]:
        ids, att, labels, sel = make_batch(pairs, self.pad_id, self.device, self.positions)
        caps: dict[str, dict[str, Tensor]] = {}
        handles = []

        def make_hook(name):
            def hook(mod, inputs, output):
                caps[name] = {"h": inputs[0].detach()[sel].float()}

                def grad_hook(g):
                    caps[name]["g"] = g.detach()[sel].float()

                output.register_hook(grad_hook)

            return hook

        for n, m in self.modules.items():
            handles.append(m.register_forward_hook(make_hook(n)))
        try:
            with torch.enable_grad():
                hidden = self.model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
                mask = labels != -100
                logits = self.model.lm_head(hidden[mask]).float()
                loss = F.cross_entropy(logits, labels[mask], reduction="sum")
                loss.backward()
        finally:
            for h in handles:
                h.remove()
        for m in self.modules.values():
            m.weight.grad = None
        return {n: (c["h"], c["g"]) for n, c in caps.items()}

    @torch.no_grad()
    def _key_covariance(self, rows: list[dict] | None) -> dict[str, Tensor]:
        """Mean outer product of module inputs over generic text (unedited model)."""
        if not rows:
            raise ValueError("preserve_lambda > 0 needs preserve_rows")
        pairs = encode_rows(self.tok, rows)
        sums = {n: torch.zeros(s[1], s[1], device=self.device) for n, s in self.shape.items()}
        count = 0
        for i in range(0, len(pairs), 64):
            chunk = [(p + a, [a[-1]]) for p, a in pairs[i : i + 64]]  # full text as input
            ids, att, _, _ = make_batch(chunk, self.pad_id, self.device)
            keep = att.bool()
            caps = {}
            handles = [
                m.register_forward_hook(lambda mod, inp, out, n=n: caps.__setitem__(n, inp[0][keep].float()))
                for n, m in self.modules.items()
            ]
            try:
                self.model.model(input_ids=ids, attention_mask=att, use_cache=False)
            finally:
                for h in handles:
                    h.remove()
            for n, k in caps.items():
                sums[n] += k.T @ k
            count += int(keep.sum())
        return {n: s / count for n, s in sums.items()}

    # ---- one editing turn ---------------------------------------------------
    def edit_turn(self, rows: list[dict]) -> None:
        pairs = encode_rows(self.tok, rows)
        hs: dict[str, list[Tensor]] = {n: [] for n in self.modules}
        gs: dict[str, list[Tensor]] = {n: [] for n in self.modules}
        for i in range(0, len(pairs), self.chunk):
            for n, (h, g) in self._collect(pairs[i : i + self.chunk]).items():
                hs[n].append(h)
                gs[n].append(g)
        H = {n: torch.cat(v) for n, v in hs.items()}
        G = {n: torch.cat(v) for n, v in gs.items()}
        if self.norm == "lifelong" or (self.norm == "frozen" and self.turn == 0):
            for n in self.modules:
                self.normalizers[self.shape[n]].update(torch.cat([H[n], G[n]], 1))
        with torch.no_grad():
            for n, m in self.modules.items():
                h, g = H[n], G[n]
                d_in = h.shape[1]
                z = torch.cat([h, g], 1)
                z_hat = z if self.norm == "none" else self.normalizers[self.shape[n]].normalize(z)
                h_t, v_t = z_hat[:, :d_in], z_hat[:, d_in:]
                v = -self.eta * h_t.pow(2).sum(1, keepdim=True) * v_t
                if self.C0 is None and h.shape[0] < d_in:
                    # (H^T H + I)^-1 H^T V == H^T (H H^T + I)^-1 V  (push-through identity)
                    eye = torch.eye(h.shape[0], device=h.device)
                    delta = h.T @ torch.linalg.solve(h @ h.T + eye, v)
                else:
                    A = h.T @ h + torch.eye(d_in, device=h.device)
                    if self.C0 is not None:
                        A = A + self.preserve_lambda * self.C0[n]
                    delta = torch.linalg.solve(A, h.T @ v)
                self.cum[n] += delta.T
                m.weight.copy_((self.base[n] + self.cum[n]).to(m.weight.dtype))
        self.turn += 1

    def delta(self) -> dict[str, Tensor]:
        return {f"{n}.weight": c for n, c in self.cum.items()}


def load_jsonl(path: str | Path, limit: int | None = None) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit is not None and len(rows) >= limit:
                    break
    return rows
