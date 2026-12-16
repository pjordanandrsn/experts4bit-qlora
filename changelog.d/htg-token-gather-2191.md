### Hybrid training can read the gate_up input from the token rows (`E4B_HYBRID_TRAIN_GATHER=tokens`, opt-in; #2191)

- `enable_hybrid_train` reads `E4B_HYBRID_TRAIN_GATHER` once: `rows` (the default, today's path) or `tokens`. Any other value
  raises before anything is patched.
- Under `tokens` each bus gathers its rows straight from the token rows through a composed index, so the fp32 copy of the layer
  input with one row per (token, expert) is never built. The forward output is the same bytes. The gradient to the layer input
  is folded to token rows in a fixed order and is not the same bytes.
- `tokens` refuses a compute dtype other than bf16, fp16 or fp32.
- `hybrid_train_stats(model)` reads the mode and two per-module call counters back.
- `tests/test_hybrid_token_gather.py` runs the shipped code in both arms on CPU over stand-in kernels, with seven mutants that
  must each fail. It is Level 1 of `bench/htg/HTG-PREREG.md`. No number is claimed: the box run is Level 2.
