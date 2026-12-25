# `cc12-5070c-2`: lane CC12's Amendment 2, one RTX 5070 12 GB, VOID, the card out of memory

One server with one RTX 5070 and no screen, on 2026-12-25, from `d130941830a4b314cc5b3e75a1173a2f4337f0c0`, which is on
`registration/cc12`. It ran only the arm `long_set`: the 19 steps planned for `cc12-5070u-1`, with `E4B_CHUNKED_LM_LOSS=1`. The process died in the
second of them. The reading is in [`../../RESULTS-cc12.md`](../../RESULTS-cc12.md). It is the repeat of `cc12-5070c-1`, a box that never
started and left nothing to read.

- `verdict.json`: the box's own reading, made by `cc12_reduce.py`. `pins.json`: the installed versions, the card, its link speed.
  `registration.json`: what was recorded about the registration at the start.
- `events/long_set.jsonl`: the load, the first evaluation, the one finished step, and `died`: the error, the step and PyTorch's peaks in
  that step. Its `out_of_memory` is false because the box asks for PyTorch's own out-of-memory error, and this one came from CUDA.
- `processes.jsonl`: the arm's process, with its host memory and what the whole card held. `summary.txt`: the box's order of work.
- `card_long_set.txt.gz`: one line a second of clocks, temperature, slow-down reasons, memory in use and power.
- `logs/long_set.log`: what the trainer printed, with the whole trace of the error.
- `SHA256SUMS`: the digests of every file. The ones also in `STORE-ONLY.sha256` are of files kept elsewhere: the card samples before they
  were compressed, and the box's two step tables, which equal `../../cc12_steps.json` and `../../cc12_steps_update.json`.
