### Memory estimates rise: they now cover shorter micro-batches too

A micro-batch a little under 16,384 routed rows (2,048 tokens at 8 experts a token) needs more memory than one just above: below that size the kernel pads every expert to the widest one. `estimate_qlora_footprint` priced only the length it was given, so with a token budget it could be gigabytes too low. **It now prices the most expensive length up to the given one**, on a line of its own that names that length.

| Qwen3.6-35B-A3B, rank 2, up to 2,048 tokens, RTX 5090 | measured peak | estimate, now | before |
|---|---|---|---|
| whole model | 27.2 to 27.3 GB | 27.0 GB | 24.4 GB |
| half its experts | 17.2 to 17.3 GB | 17.7 GB | 15.7 GB |

- **Many estimates rise, some by more than 4 GB**; most with fp32 adapters. Nothing about a run changes.
- Rows that all have one length, such as packed rows: `fixed_length=True` gives the old number.
- The whole model still reads 0.2 to 0.3 GB low, and we do not know why. Compare with a measured peak before you trust it to the last gigabyte.
- A layer-major step is priced as before, from the lengths you give.
