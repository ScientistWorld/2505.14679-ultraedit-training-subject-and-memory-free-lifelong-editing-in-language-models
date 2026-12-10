"""Command-line entry for the gym's editor protocol (see method/protocol.py).

    python3 -m method.editor_main <workdir> --editor ultraedit --eta 1e-5 --modules qwen2.5-paper
    python3 -m method.editor_main <workdir> --editor finetune --lr 1e-5 --steps 10 --modules qwen2.5-paper
"""
from __future__ import annotations

import argparse
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from method.protocol import serve
from method.ultraedit import UltraEditor, load_jsonl, resolve_modules

MODEL_PATH = "data/downloads/Qwen2.5-1.5B-Instruct"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir")
    ap.add_argument("--editor", choices=["ultraedit", "finetune"], default="ultraedit")
    ap.add_argument("--model", default=MODEL_PATH)
    ap.add_argument("--modules", default="qwen2.5-paper")
    ap.add_argument("--chunk", type=int, default=50)
    # UltraEdit
    ap.add_argument("--eta", type=float, default=1e-6)
    ap.add_argument("--norm", choices=["lifelong", "frozen", "none"], default="lifelong")
    ap.add_argument("--positions", choices=["all", "first"], default="all")
    ap.add_argument("--preserve-lambda", type=float, default=0.0)
    ap.add_argument("--preserve-file", default="data/ultraedit_stream/train_unrelated.jsonl")
    ap.add_argument("--preserve-n", type=int, default=2000)
    # Fine-tuning baseline
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--steps", type=int, default=10)
    return ap


def build_editor(args: argparse.Namespace):
    device = os.environ.get("EDIT_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16).to(device)
    modules = resolve_modules(args.modules)
    if args.editor == "finetune":
        from method.finetune import FineTuneEditor

        return FineTuneEditor(model, tok, modules, lr=args.lr, steps=args.steps, chunk=args.chunk)
    rows = load_jsonl(args.preserve_file, args.preserve_n) if args.preserve_lambda > 0 else None
    return UltraEditor(
        model,
        tok,
        modules,
        eta=args.eta,
        norm=args.norm,
        positions=args.positions,
        chunk=args.chunk,
        preserve_lambda=args.preserve_lambda,
        preserve_rows=rows,
    )


def main() -> None:
    args = build_parser().parse_args()
    serve(lambda: build_editor(args))


if __name__ == "__main__":
    main()
