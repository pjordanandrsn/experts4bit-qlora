### Hybrid training gathers the gate_up input from the token rows by default (`E4B_HYBRID_TRAIN_GATHER`, #2191)

`enable_hybrid_train` (the trainer's `TRAIN_ARENA` path) no longer builds the fp32 copy of each layer's input with one
row per (token, expert). Each bus gathers its rows straight from the token rows. Lane HTG read this path against the
old one and it held every prediction (`bench/htg/RESULTS-htg.md`).

- **What changes by default.** One layer's forward allocates about 64 MiB less on Qwen3-30B-A3B at 1,024 tokens. The
  layer's output and its adapter gradients are the same bytes. The gradient to the layer input is not the same bytes:
  it moved by at most 4.62e-3 in relative L2 norm, about what the old path moves against itself, so a training run's
  losses are not bit-for-bit the losses of the old default.
- **The way back.** `E4B_HYBRID_TRAIN_GATHER=rows` is the previous default, unchanged.
- **The default never refuses.** The token gather is value-neutral for bf16, fp16 and fp32 only. With the flag
  unset, a module with any other compute dtype keeps `rows`, as before. An explicit `tokens` still refuses that
  dtype by name.
- `hybrid_train_stats(model)` now also says where each module's mode came from (`gather_source`: the flag or the
  default), and `gather` is the mode the module ran.
- **Not covered by the reading.** It was read at bf16 on a fixture of random token ids, on Qwen3-30B-A3B. fp16 and
  fp32 rest on the CPU tests. The step's peak memory and time were recorded and not predicted: no speed or
  step-peak claim is made.

Tests: `tests/test_hybrid_gather_default.py` (what an unset flag runs, through the shipped `enable_hybrid_train` on a
stand-in tier); the Level 1 file's one assertion of the default; and the box rehearsal's refusal cases, where an
unset flag is now arm T's.
