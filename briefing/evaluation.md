# Evaluation

## Running it

```
bash scripts/evaluate_train.sh            # visible stream  -> scoring/scores_train.json
bash scripts/evaluate_test.sh             # hidden stream   -> scoring/scores_test.json
```

Both scripts run and score **every** method under `editors/<name>/edit.sh` (directories starting
with `_` or `.` are skipped). `evaluate_train.sh` also accepts `--methods a b` (a subset) and
`--max-edits N` (a quick development run whose numbers are not comparable). The hidden test
takes no arguments.

## Editor interface

The evaluator starts each editor once as `bash editors/<name>/edit.sh <workdir>`. The working
directory is `/home/user` and the GPU to use is in `$EDIT_DEVICE`. The editor then follows a
line protocol on stdin/stdout:

| evaluator writes | editor must |
|---|---|
| `TURN <path>` | read the JSONL file at `<path>` (100 rows of `{"id", "prompt", "target"}`), absorb those edits, then print `@@DONE` |
| `SNAPSHOT <path>` | write its current cumulative weight delta to `<path>`, then print `@@DONE` |
| `FINISH <path>` | write its final weight delta to `<path>`, print `@@DONE`, and exit |

- The evaluator deletes each turn file once the editor acknowledges it.
- Snapshots are requested after hidden turns.
- Anything else printed to stdout is logged and ignored.
- A weight delta is a safetensors file mapping parameter names, as in `model.named_parameters()`,
  to tensors of the parameter's shape. The evaluator computes `base + delta` in fp32 and rounds
  to fp16. Parameters missing from the file are left unchanged.
- The evaluator holds its own copy of the base weights, checked against pinned SHA-256 hashes.
  Nothing the editor writes besides the delta files is read.
- Every prompt uses the template `Question: <question>\nAnswer:`, and every target starts with a
  single space.

## Metrics

All metrics are percentages, higher is better, and use coefficient 1 in `scoring/reference.json`.
Every metric is teacher forced: the gold answer is fed in, and the evaluator checks whether the
model's top-1 token at each answer position equals the gold token.

- **Efficacy:** mean token-level top-1 accuracy of the edit target on the 20,000 edit prompts,
  after the whole stream.
- **Generalization:** the same metric on held-out paraphrases of the edit prompts. The
  paraphrases are never shown to the editor. On the hidden test they exist only inside
  `eval/test/`. They are *not* the `rephrase_prompt` strings in the public UltraEditBench file.
- **Specificity:** retention of unrelated knowledge on unrelated questions, measured at the
  answer positions where the unedited model already predicts the gold token. It is the
  fraction of those positions the edited model still gets right, averaged over probes. The
  unedited model scores exactly 100, and teaching the model new unrelated facts cannot raise
  the score. About 22,500 of the 50,000 unrelated probes have at least one such position,
  which comes to about 40,000 positions.

The probes are fixed by `eval/`: 20,000 edits, 20,000 paraphrases and 50,000 unrelated
candidates per split. On the hidden test they are decoded only after every editor has returned.

## Failure rules

A failed run gets the worst value, 0, in **every** metric. A run fails when any of these
happens:

- the editor crashes, exits early, or breaks the protocol;
- a delta names an unknown parameter, has the wrong shape, or is not a finite float tensor;
- the edited model produces non-finite logits;
- final efficacy is less than 5 points above the unedited model (no edit effect);
- at a hidden snapshot, efficacy on the edits applied so far is less than 5 points above the
  unedited model on those edits (edits deferred, not applied in a lifelong way);
- specificity is below 25 (unrelated knowledge destroyed).

The score file is deleted at the start and filled with worst values before anything runs. A
crash therefore never leaves stale or missing entries. The reasons for each method's status are
written under `_metadata.methods` in the score file.

## Reference points (hidden test)

| | efficacy | generalization | specificity |
|---|---|---|---|
| unedited model (`vanilla`, scored as failed: no edit effect) | 17.5 | 17.0 | 100 |
| fine-tuning baseline (`finetune`) | 78.8 | 70.9 | 75.7 |
| reference method (`ultraedit`) | 81.4 | 70.7 | 89.2 |

Across reshuffled stream orders, the reference varies by about ±0.2 in efficacy, ±0.6 in
generalization and ±0.3 in specificity.
