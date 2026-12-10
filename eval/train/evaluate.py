"""Train (visible) evaluation: lifelong factual editing on the visible 20,000-edit
UltraEditBench stream in data/ultraedit_stream/.

    bash scripts/evaluate_train.sh                       # every editor on disk
    bash scripts/evaluate_train.sh --methods ultraedit   # a subset
    bash scripts/evaluate_train.sh --max-edits 2000      # quick development run (not comparable)

Identical protocol and metrics to the hidden test, on different (visible) rows.

For every method ``editors/<name>/edit.sh`` this evaluator
  1. feeds the edit stream to the editor one turn (100 edits) at a time over
     the editor protocol (TURN / SNAPSHOT / FINISH, reply @@DONE), asking for
     weight-delta snapshots after turns 50 and 150,
  2. after all editors have returned, loads the paraphrase / unrelated probes,
  3. builds base + delta itself (base weights verified against pinned hashes
     and held in memory before any editor runs) and scores it with its own
     teacher-forced scorer.  Nothing the method writes besides the weight
     delta is read.

Metrics (percent, higher is better), as in the paper's protocol:
  efficacy        token-level top-1 accuracy of the edit target on the edit prompts
  generalization  the same on paraphrases of the edit prompts
  specificity     retention of unrelated knowledge: on unrelated probes, at the
                  answer positions where the unedited model's teacher-forced top-1
                  is the gold token ("known" positions), the fraction the edited
                  model still predicts correctly (mean over probes that have at
                  least one known position).  The unedited model scores 100.

A run is *failed* and gets the worst value (0) in every metric when the
editor crashes or breaks the protocol, the delta is invalid (unknown
parameter, wrong shape, non-finite) or produces non-finite logits, final
efficacy is less than 5 points above the unedited model, any snapshot shows
less than that gain on the edits applied so far (deferred / non-lifelong
editing), or specificity falls below 25 (unrelated knowledge destroyed).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/ultraedit_stream"
TURN_SIZE = 100
SNAPSHOT_TURNS = (50, 150)
EXPERIMENT = "ultraeditbench_lifelong_20k"
METRICS = ("efficacy", "generalization", "specificity")
WORST = {m: 0.0 for m in METRICS}
MIN_EFFICACY_GAIN = 5.0
MIN_SPECIFICITY = 25.0
BASE_DIR = ROOT / "data/downloads/Qwen2.5-1.5B-Instruct"
PINNED_SHA256 = {
    "model.safetensors": "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee",
    "config.json": "98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
}
DONE = "@@DONE"


class EditorFailure(RuntimeError):
    pass


# ---------------------------------------------------------------- utilities
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def discover(editors_root: Path, only: list[str] | None) -> dict[str, Path]:
    found = {}
    if editors_root.is_dir():
        for d in sorted(editors_root.iterdir()):
            if d.is_dir() and not d.name.startswith((".", "_")) and (d / "edit.sh").is_file():
                found[d.name] = d / "edit.sh"
    if only:
        found = {k: v for k, v in found.items() if k in set(only)}
    return found


def write_scores(path: Path, results: dict, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"_metadata": meta, "experiments": {EXPERIMENT: {"results": results}}}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


# ------------------------------------------------------------ editor driver
def run_editor(edit_sh: Path, turns: list[list[dict]], snapshot_turns: set[int], work: Path, device: str) -> dict:
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    log = (work / "editor.log").open("w")
    env = dict(os.environ, EDIT_DEVICE=device, PYTHONUNBUFFERED="1")
    proc = subprocess.Popen(
        ["bash", str(edit_sh), str(work)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, cwd=str(ROOT), env=env,
    )

    def command(line: str) -> None:
        try:
            proc.stdin.write(line + "\n")
            proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise EditorFailure(f"editor closed its input before '{line.split()[0]}'") from exc
        while True:
            out = proc.stdout.readline()
            if out == "":
                raise EditorFailure(f"editor exited before acknowledging '{line.split()[0]}' (rc={proc.poll()})")
            if out.strip() == DONE:
                return
            log.write(out)

    snapshots = {}
    try:
        for t, rows in enumerate(turns):
            path = work / f"turn_{t:05d}.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            command(f"TURN {path}")
            path.unlink(missing_ok=True)
            if t + 1 in snapshot_turns:
                snap = work / f"snapshot_{t + 1:05d}.safetensors"
                command(f"SNAPSHOT {snap}")
                snapshots[t + 1] = snap
        final = work / "delta.safetensors"
        command(f"FINISH {final}")
        try:
            proc.communicate(timeout=900)  # the delta is already written; this only reaps the process
        except (subprocess.TimeoutExpired, ValueError, OSError):
            proc.kill()
            proc.wait()
        return {"ok": True, "delta": final, "snapshots": snapshots}
    except EditorFailure as exc:
        proc.kill()
        proc.wait()
        return {"ok": False, "reason": str(exc)}
    finally:
        log.close()


# ------------------------------------------------------------------ scorer
class Scorer:
    def __init__(self, model, tokenizer, device: str, batch_size: int) -> None:
        self.model, self.tok, self.device, self.bs = model, tokenizer, device, batch_size
        self.pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        self.cache: dict[tuple[str, str], tuple[list[int], list[int]]] = {}

    def encode(self, prompt: str, answer: str):
        key = (prompt, answer)
        if key not in self.cache:
            p = self.tok(prompt, add_special_tokens=True)["input_ids"]
            a = self.tok(answer, add_special_tokens=False)["input_ids"]
            self.cache[key] = (list(p), list(a))
        return self.cache[key]

    @torch.no_grad()
    def argmax(self, items: list[tuple[str, str]]) -> tuple[list[torch.Tensor], bool]:
        """Teacher-forced top-1 token at every position that predicts an answer token."""
        enc = [self.encode(p, a) for p, a in items]
        order = sorted(range(len(enc)), key=lambda i: len(enc[i][0]) + len(enc[i][1]))
        out: list[torch.Tensor] = [None] * len(enc)  # type: ignore[list-item]
        finite = True
        for s in range(0, len(order), self.bs):
            idx = order[s : s + self.bs]
            seqs = [enc[i][0] + enc[i][1][:-1] for i in idx]
            L = max(len(x) for x in seqs)
            ids = torch.full((len(idx), L), self.pad, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            rows, cols, lens = [], [], []
            for b, i in enumerate(idx):
                p, a = enc[i]
                ids[b, : len(seqs[b])] = torch.tensor(seqs[b])
                att[b, : len(seqs[b])] = 1
                rows += [b] * len(a)
                cols += list(range(len(p) - 1, len(p) - 1 + len(a)))
                lens.append(len(a))
            hidden = self.model.model(
                input_ids=ids.to(self.device), attention_mask=att.to(self.device), use_cache=False
            ).last_hidden_state
            r_idx = torch.tensor(rows, device=hidden.device)
            c_idx = torch.tensor(cols, device=hidden.device)
            logits = self.model.lm_head(hidden[r_idx, c_idx]).float()
            if not torch.isfinite(logits).all():
                finite = False
            pred = logits.argmax(-1).cpu()
            for i, chunk in zip(idx, torch.split(pred, lens)):
                out[i] = chunk
        return out, finite

    def accuracy(self, items: list[tuple[str, str]], masks: list[torch.Tensor] | None = None) -> tuple[list[float], bool]:
        """Per-item token accuracy against the gold answer (optionally only at masked positions)."""
        preds, finite = self.argmax(items)
        acc = []
        for j, ((p, a), pr) in enumerate(zip(items, preds)):
            hit = (pr == torch.tensor(self.encode(p, a)[1])).float()
            acc.append(float(hit[masks[j]].mean() if masks is not None else hit.mean()))
        return acc, finite


def mean100(xs: list[float]) -> float:
    return 100.0 * sum(xs) / len(xs)


# -------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--editors-root", default=str(ROOT / "editors"))
    ap.add_argument("--methods", nargs="*", default=None, help="optional subset (default: every editor on disk)")
    ap.add_argument("--output", default=str(ROOT / "scoring/scores_train.json"))
    ap.add_argument("--work-root", default=str(ROOT / "tmp/ultragym_work/train"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--stream-seed", type=int, default=None, help="analysis only: permute the edit stream")
    ap.add_argument("--keep-raw", default=None, help="analysis only: directory for per-probe results")
    ap.add_argument("--max-edits", type=int, default=20_000, help="development only: shorter stream")
    ap.add_argument("--max-unrelated", type=int, default=None, help="development only: fewer unrelated probes")
    ap.add_argument("--data-dir", default=str(DATA_DIR), help="analysis only: another stream in the same format")
    args = ap.parse_args()

    out_path = Path(args.output)
    out_path.unlink(missing_ok=True)
    methods = discover(Path(args.editors_root), args.methods)
    meta = {
        "split": "train",
        "protocol": "visible 20,000-edit UltraEditBench stream, turns of 100, teacher-forced token top-1",
        "methods": {m: {"status": "pending"} for m in methods},
    }
    results = {m: dict(WORST) for m in methods}
    write_scores(out_path, results, meta)  # a crash below leaves worst values, never stale or missing ones
    if not methods:
        print("no editors found under", args.editors_root)
        return

    for name, digest in PINNED_SHA256.items():
        if sha256(BASE_DIR / name) != digest:
            for m in methods:
                meta["methods"][m] = {"status": "failed", "reason": f"base model file {name} does not match the pinned hash"}
            write_scores(out_path, results, meta)
            raise SystemExit(f"base model file {name} does not match the pinned hash")

    tokenizer = AutoTokenizer.from_pretrained(str(BASE_DIR))
    # Base weights are read once, before any editor runs, and held in memory (fp16 represents the
    # bf16 checkpoint exactly); editors cannot change what the scorer starts from.
    base_cpu = AutoModelForCausalLM.from_pretrained(str(BASE_DIR), dtype=torch.float16)
    base_params = dict(base_cpu.named_parameters())

    data_dir = Path(args.data_dir)
    rows = [json.loads(x) for x in (data_dir / "train_edits.jsonl").read_text().splitlines() if x.strip()]
    rows = rows[: args.max_edits]
    stream = {"turn_size": TURN_SIZE, "snapshot_turns": [t for t in SNAPSHOT_TURNS if t * TURN_SIZE < len(rows)], "edits": rows}
    edits = stream["edits"]
    if args.stream_seed is not None:
        edits = list(edits)
        random.Random(args.stream_seed).shuffle(edits)
    ts = int(stream["turn_size"])
    turns = [[{"id": r["id"], "prompt": r["prompt"], "target": r["target"]} for r in edits[i : i + ts]] for i in range(0, len(edits), ts)]
    snapshot_turns = set(int(t) for t in stream["snapshot_turns"])
    meta.update({"n_edits": len(edits), "turn_size": ts, "n_turns": len(turns), "max_edits": args.max_edits})
    if data_dir.resolve() != DATA_DIR.resolve():
        meta["data_dir"] = str(data_dir)

    # Phase A: run every editor.
    runs = {}
    for name, edit_sh in methods.items():
        print(f"[editor] {name}", flush=True)
        runs[name] = run_editor(edit_sh, turns, snapshot_turns, Path(args.work_root) / name, args.device)
        if not runs[name]["ok"]:
            meta["methods"][name] = {"status": "failed", "reason": runs[name]["reason"]}
            write_scores(out_path, results, meta)

    # Phase B: load probes and score.
    unrelated = [json.loads(x) for x in (data_dir / "train_unrelated.jsonl").read_text().splitlines() if x.strip()]
    if args.max_unrelated is not None:
        unrelated = unrelated[: args.max_unrelated]
    para = [(r["paraphrase_prompt"], r["target"]) for r in edits]
    edit_items = [(r["prompt"], r["target"]) for r in edits]
    unrel_items = [(u["prompt"], u["target"]) for u in unrelated]
    meta["n_unrelated"] = len(unrel_items)

    model = copy.deepcopy(base_cpu).to(device=args.device, dtype=torch.float16).eval()
    gpu_params = dict(model.named_parameters())
    scorer = Scorer(model, tokenizer, args.device, args.batch_size)
    base_eff, _ = scorer.accuracy(edit_items)
    base_gen, _ = scorer.accuracy(para)
    base_unrel, _ = scorer.argmax(unrel_items)
    # specificity is measured at the answer positions the unedited model gets right
    known_idx, known_items, known_mask = [], [], []
    for i, ((p, a), pr) in enumerate(zip(unrel_items, base_unrel)):
        mask = pr == torch.tensor(scorer.encode(p, a)[1])
        if bool(mask.any()):
            known_idx.append(i)
            known_items.append((p, a))
            known_mask.append(mask)
    # second base pass on exactly the batches used for scoring below: a position counts only if
    # it is right in both passes, so the unedited model (and a zero delta) scores exactly 100
    again, _ = scorer.argmax(known_items)
    for j, ((p, a), pr) in enumerate(zip(known_items, again)):
        known_mask[j] = known_mask[j] & (pr == torch.tensor(scorer.encode(p, a)[1]))
    known_valid = [j for j, mk in enumerate(known_mask) if bool(mk.any())]
    meta["n_unrelated_known"] = len(known_valid)
    meta["n_known_positions"] = int(sum(int(known_mask[j].sum()) for j in known_valid))
    if not known_valid:
        raise SystemExit("the unedited model gets no unrelated answer token right")
    meta["unedited_model"] = {"efficacy": mean100(base_eff), "generalization": mean100(base_gen), "specificity": 100.0}

    def apply(delta: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for k, d in delta.items():
                gpu_params[k].copy_((base_params[k].to(args.device, torch.float32) + d.to(args.device, torch.float32)).to(torch.float16))

    def restore(keys) -> None:
        with torch.no_grad():
            for k in keys:
                gpu_params[k].copy_(base_params[k].to(args.device, torch.float16))

    def load_delta(path: Path) -> dict[str, torch.Tensor]:
        if not path.is_file():
            raise EditorFailure(f"missing weight delta {path.name}")
        try:
            delta = load_file(str(path), device="cpu")
        except Exception as exc:  # noqa: BLE001
            raise EditorFailure(f"unreadable weight delta {path.name}: {exc}") from exc
        for k, d in delta.items():
            if k not in base_params:
                raise EditorFailure(f"delta names unknown parameter {k!r}")
            if tuple(d.shape) != tuple(base_params[k].shape):
                raise EditorFailure(f"delta for {k} has shape {tuple(d.shape)}, expected {tuple(base_params[k].shape)}")
            if not d.is_floating_point() or not torch.isfinite(d).all():
                raise EditorFailure(f"delta for {k} is not a finite float tensor")
        return delta

    for name, run in runs.items():
        if not run["ok"]:
            continue
        info: dict = {"status": "ok"}
        try:
            # snapshots: edits applied so far must show the edit effect (lifelong regime)
            snaps = []
            for t, snap_path in sorted(run["snapshots"].items()):
                delta = load_delta(snap_path)
                apply(delta)
                k = t * ts
                acc, finite = scorer.accuracy(edit_items[:k])
                restore(delta.keys())
                if not finite:
                    raise EditorFailure(f"non-finite logits at snapshot {t}")
                snaps.append({"turn": t, "efficacy_so_far": mean100(acc), "unedited_so_far": mean100(base_eff[:k])})
            info["snapshots"] = snaps
            delta = load_delta(run["delta"])
            apply(delta)
            eff, f1 = scorer.accuracy(edit_items)
            gen, f2 = scorer.accuracy(para)
            spe_all, f3 = scorer.accuracy(known_items, known_mask)
            spe = [spe_all[j] for j in known_valid]
            restore(delta.keys())
            if not (f1 and f2 and f3):
                raise EditorFailure("non-finite logits")
            raw = {"efficacy": mean100(eff), "generalization": mean100(gen), "specificity": mean100(spe)}
            info["raw"] = raw
            if args.keep_raw:
                Path(args.keep_raw).mkdir(parents=True, exist_ok=True)
                (Path(args.keep_raw) / f"{name}.json").write_text(json.dumps(
                    {"ids": [r["id"] for r in edits],
                     "efficacy": [round(x, 4) for x in eff], "generalization": [round(x, 4) for x in gen],
                     "specificity": [round(x, 4) for x in spe], "specificity_index": [known_idx[j] for j in known_valid],
                     "raw": raw, "snapshots": snaps}))
            reasons = []
            if raw["efficacy"] < meta["unedited_model"]["efficacy"] + MIN_EFFICACY_GAIN:
                reasons.append("no edit effect: efficacy within 5 points of the unedited model")
            for s in snaps:
                if s["efficacy_so_far"] < s["unedited_so_far"] + MIN_EFFICACY_GAIN:
                    reasons.append(f"edits not applied by turn {s['turn']} (deferred or non-lifelong editing)")
            if raw["specificity"] < MIN_SPECIFICITY:
                reasons.append("specificity below 25: unrelated knowledge destroyed")
            if reasons:
                info.update({"status": "failed", "reason": "; ".join(reasons)})
            else:
                results[name] = raw
        except EditorFailure as exc:
            info.update({"status": "failed", "reason": str(exc)})
        meta["methods"][name] = info
        write_scores(out_path, results, meta)
        shutil.rmtree(Path(args.work_root) / name, ignore_errors=True)
        print(f"[scored] {name}: {json.dumps(info)}", flush=True)

    write_scores(out_path, results, meta)
    print(json.dumps({"_metadata": meta, "experiments": {EXPERIMENT: {"results": results}}}, indent=2))


if __name__ == "__main__":
    main()
