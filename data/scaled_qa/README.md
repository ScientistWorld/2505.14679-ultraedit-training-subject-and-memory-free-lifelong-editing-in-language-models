# Scaled Factual Editing Data

This tracked JSONL file provides a small, deterministic model-editing task for
the reproduction. Each row has an edit query, a paraphrased equivalent query,
and an unrelated query whose answer should remain stable.

The original paper evaluates on ZsRE, FEVER, WikiBigEdit, UnKE, and
UltraEditBench at 20K to 2M edits on multi-billion-parameter LMs. This scaled
set keeps the same factual QA editing protocol and metrics while fitting a
single short compute job.
