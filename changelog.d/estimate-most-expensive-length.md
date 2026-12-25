### Memory estimates rise: they now cover shorter micro-batches too

A micro-batch a little under 16,384 routed rows (2,048 tokens at 8 experts a token) needs more memory than one just above: below that size the kernel pads every expert to the widest one. The training loss and the evaluation loss have such a limit too, from which they are computed in chunks. `estimate_qlora_footprint` priced only the length it was given, so with a token budget it could be gigabytes too low. **It now prices the most expensive length up to the given one**, on a line of its own that names that length.

| Qwen3.6-35B-A3B, text model alone, rank 2, up to 2,048 tokens, one H100 | measured peak | estimate, now | before |
|---|---|---|---|
| whole model ([receipt](../bench/sapi/receipts/sapi-h100-1/train-api.json)) | 27.08 GB | 27.02 GB | 24.38 GB |
| half its experts ([receipt](../bench/rct/receipts/rct-h100-1/train-sql.json)) | 17.23 GB | 17.66 GB | 15.68 GB |

- **Many estimates rise, some by more than 4 GB**; most with fp32 adapters. Nothing about a run changes.
- Every caller gets the higher number unless it passes `fixed_length=True`, for rows that all have one length, such as packed rows.
- The published Qwen3.6 config includes the vision part, and its loss is never chunked. With bf16 adapters it is priced as before. With fp32 adapters the padding rule still applies: rank 16 at 2,048 tokens rises from 43.86 to 47.90 GB.
- The kernel's `NF4_QLORA_PAD_BUCKETS` settings are not read. A run that sets them can need more.
- The whole model still reads a little low, and we do not know why. Compare with a measured peak before you trust it to the last gigabyte.
- A layer-major step is priced as before, from the lengths you give.
