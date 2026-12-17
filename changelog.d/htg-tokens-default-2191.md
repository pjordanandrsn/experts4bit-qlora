### Hybrid training gathers the gate_up input from the token rows by default (`E4B_HYBRID_TRAIN_GATHER`, #2191)

`enable_hybrid_train` (the trainer's `TRAIN_ARENA` path) no longer builds the fp32 copy of each layer's input with one
row per (token, expert). Each bus gathers its rows straight from the token rows. Lane HTG read this path against the
old one on Qwen3-30B-A3B (`bench/htg/RESULTS-htg.md`), OLMoE-1B-7B, Qwen3.6-35B-A3B and Mixtral-8x7B. No prediction
read FALSIFIED on the first three; on Mixtral-8x7B the loss over eight training steps did (the scope below).

- **What changes by default.** One layer's forward allocates about 64 MiB less on Qwen3-30B-A3B at 1,024 tokens. The
  layer's output and its adapter gradients are the same bytes. The gradient to the layer input is not the same bytes:
  it moved by at most 4.72e-3 in relative L2 norm on Blackwell, Hopper and Ada, about what the old path moves against
  itself, so a training run's losses are not bit-for-bit the losses of the old default.
- **The way back.** `E4B_HYBRID_TRAIN_GATHER=rows` is the previous default, unchanged.
- **Scope, Mixtral-8x7B.** There a training run's loss under `tokens` departs from `rows` beyond lane HTG's registered
  P5 bar (0.01 on the largest gap between the two arms' losses at the same step, over eight steps). Each box is read
  alone, since the adapters' starting values differ between card models: the gap was 0.0430 on an L40S at 1,024 tokens
  (two hosts, the same losses on both), 0.3844 on an H100 NVL at 1,024 tokens and 0.0137 on an H100 NVL at 4,096. On
  every box each arm repeated its own losses exactly and the arms parted from step 3, so the gap is the arms'
  difference, not noise (`htg-mixtral-l40s-1`, `htg-mixtral-l40s-2`, `htg-mixtral-h100nvl-1`,
  `htg4k-mixtral-h100nvl-5`; their rows are in #2236). The per-layer readings (P1 to P4) held on all four and still
  hold. Lane MNULL (#2238) then read the gap against a valid rounding change, on one L40S, Mixtral-8x7B at 1,024
  random token ids, 8 steps and three seeds (`mnull-step-mixtral-l40s-1`): there the 8-step losses under `tokens` part
  from those under `rows` by no more than three times what a different valid rounding of the same gradient does (`G_B`
  0.0819, `G_N` 0.1151, the medians over the seeds of each one's largest 8-step gap from `rows`; P1 HELD), and that
  rounding alone parts them by more than HTG's 0.01 (P2 HELD). So in that regime the gap is no evidence of a
  token-gather defect, and HTG's 0.01 bar is below Mixtral's own sensitivity to a valid rounding change of that kind.
  MNULL's reading covers that regime only: not the 4,096-token fixture, other cards, text batches or longer training.
  `rows` keeps the old trajectory. The default moves on Mixtral by the owner's decision; no mechanism is claimed.
- **The default never refuses.** The token gather is value-neutral for bf16, fp16 and fp32 only. With the flag
  unset, a module with any other compute dtype keeps `rows`, as before. An explicit `tokens` still refuses that
  dtype by name.
- `hybrid_train_stats(model)` now also says where each module's mode came from (`gather_source`: the flag or the
  default), and `gather` is the mode the module ran.
- **Not covered by the reading.** It was read at bf16 on fixtures of random token ids (1,024 and 4,096 tokens), not
  text. fp16 and fp32 rest on the CPU tests. The step's peak memory and time were recorded and not predicted: no speed
  or step-peak claim is made.

Tests: `tests/test_hybrid_gather_default.py` (what an unset flag runs, through the shipped `enable_hybrid_train` on a
stand-in tier); the Level 1 file's one assertion of the default; and the box rehearsal's refusal cases, where an
unset flag is now arm T's.
