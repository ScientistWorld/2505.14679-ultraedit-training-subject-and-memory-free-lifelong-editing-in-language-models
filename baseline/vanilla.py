"""Unedited-model baseline: acknowledges every turn and returns a zero delta."""
from __future__ import annotations

import json
import sys

import torch

from method.protocol import serve

MODEL_PATH = "data/downloads/Qwen2.5-1.5B-Instruct"


class NoEdit:
    def __init__(self) -> None:
        hidden = json.load(open(f"{MODEL_PATH}/config.json"))["hidden_size"]
        self.zero = torch.zeros(hidden)

    def edit_turn(self, rows: list[dict]) -> None:
        return None

    def delta(self) -> dict[str, torch.Tensor]:
        return {"model.norm.weight": self.zero}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: python3 -m baseline.vanilla <workdir>")
    serve(NoEdit)
