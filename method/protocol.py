"""Method side of the gym's editor protocol (see briefing/evaluation.md).

The evaluator starts ``bash editors/<name>/edit.sh <workdir>`` once and then
talks to it over stdin/stdout, one command per line:

  TURN <path>      apply the edit requests in <path> (jsonl rows with
                   "id", "prompt", "target") to the current model
  SNAPSHOT <path>  write the current weight delta to <path> (safetensors)
  FINISH <path>    write the final weight delta to <path>, then exit

After finishing each command the editor prints the line ``@@DONE``.  Turns
arrive one at a time; the next turn's file is written only after the
previous ``@@DONE``.  A weight delta maps parameter names of the base model
(``model.named_parameters()``) to tensors of the same shape; the evaluator
scores ``base + delta``.
"""
from __future__ import annotations

import json
import sys
from typing import Callable, Protocol

import torch
from safetensors.torch import save_file

DONE = "@@DONE"


class Editor(Protocol):
    def edit_turn(self, rows: list[dict]) -> None: ...

    def delta(self) -> dict[str, torch.Tensor]: ...


def save_delta(delta: dict[str, torch.Tensor], path: str) -> None:
    tensors = {k: v.detach().to("cpu", torch.float32).contiguous() for k, v in delta.items()}
    save_file(tensors, path)


def serve(make_editor: Callable[[], Editor]) -> None:
    editor = make_editor()
    while True:
        line = sys.stdin.readline()
        if not line:
            return
        line = line.strip()
        if not line:
            continue
        cmd, _, arg = line.partition(" ")
        if cmd == "TURN":
            with open(arg) as f:
                rows = [json.loads(x) for x in f if x.strip()]
            editor.edit_turn(rows)
        elif cmd in ("SNAPSHOT", "FINISH"):
            save_delta(editor.delta(), arg)
        else:
            raise ValueError(f"unknown command {cmd!r}")
        print(DONE, flush=True)
        if cmd == "FINISH":
            return
