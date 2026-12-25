# `cc12-3060m-2`: lane CC12's Amendment 5, one RTX 3060 12 GB, READ: FITS, margin UNREAD

One server with one RTX 3060 and no screen, on 2026-12-25, from `a230cc93445a07f35fb5d583a770181557616a01`, the head of `registration/cc12` at the time.
It ran only the arm `long_set`: the 19 steps planned for `cc12-5070u-1`, with `E4B_CHUNKED_LM_LOSS=1`, on the package that keeps 256 MiB for the
driver. It is the one repeat of [`cc12-3060m-1`](../cc12-3060m-1/README.md). The reading is in [`../../RESULTS-cc12.md`](../../RESULTS-cc12.md).

- `verdict.json`: the box's own reading, made by `cc12_reduce.py`. `pins.json`: the installed versions, the card, its link speed.
  `registration.json`: what was recorded about the registration at the start.
- `events/long_set.jsonl`: every load, evaluation and step with its memory peaks, micro-batches, seconds and copy counts, and the calls of
  the loss in their order.
- `room_long_set.jsonl.gz`: the watch, ten times a second what CUDA says is free on the card and what PyTorch holds, and its looks just before
  and after the copy stream is made, the cap is set and the first backward runs.
- `processes.jsonl`: the arm's process, with its host memory and what the whole card held. `summary.txt`: the box's order of work.
- `card_long_set.txt.gz`: one line a second of clocks, temperature, slow-down reasons, memory in use and power.
- `logs/long_set.log`: what the trainer printed. Its held-out losses are no reading of quality.
- `SHA256SUMS`: the digests of every file. The ones also in `STORE-ONLY.sha256` are of files kept elsewhere: the card samples and the watch
  before they were compressed, and the box's two step tables, which equal `../../cc12_steps.json` and `../../cc12_steps_update.json`.
