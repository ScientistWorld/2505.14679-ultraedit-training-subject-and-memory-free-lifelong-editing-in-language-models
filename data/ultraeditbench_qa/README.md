# UltraEditBench QA Subset

This tracked subset is derived from the public `XiaojieGu/UltraEditBench`
dataset. Each row preserves the paper's edit, equivalent paraphrase, and
unrelated question-answer fields while converting them into the local
prediction schema used by `data.prediction`.

Regenerate it after running `scripts/download.sh`:

```bash
python3 -m data.prepare_ultraeditbench_subset --limit 32
```

The unrelated prompts are taken from UltraEditBench's `loc` fields and are
filtered so they are not themselves edited prompts in this compact subset.
