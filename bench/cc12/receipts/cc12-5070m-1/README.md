# `cc12-5070m-1`: lane CC12's Amendment 4, one RTX 5070 12 GB, VOID, a fault of the package

One server with one RTX 5070 and no screen, on 2026-12-25, from `2f847773c7957523d39e38f683afdd24ee644a94`, which is on `registration/cc12`. The process
died before its first step: the package named the card without its number where PyTorch wants one. It did not run out of memory, and nothing is
read from it. Its one repeat is [`cc12-5070m-2`](../cc12-5070m-2/README.md). The reading is in [`../../RESULTS-cc12.md`](../../RESULTS-cc12.md).

- `verdict.json`: the box's own reading, made by `cc12_reduce.py`. `pins.json`: the installed versions, the card, its link speed.
- `events/long_set.jsonl`: the load, the first evaluation and `died`, the error.
- `room_long_set.jsonl.gz`: the watch, ten times a second what CUDA says is free on the card and what PyTorch holds, and its looks just before
  and after the copy stream is made. The looks at the cap show no change, since it was never set.
- `processes.jsonl`: the arm's process, with its host memory and what the whole card held. `summary.txt`: the box's order of work.
- `card_long_set.txt.gz`: one line a second of clocks, temperature, slow-down reasons, memory in use and power.
- `logs/long_set.log`: what the trainer printed, with the whole trace of the error.
- `SHA256SUMS`: the digests of every file. The ones also in `STORE-ONLY.sha256` are of files kept elsewhere: the card samples and the watch
  before they were compressed, the box's two step tables, which equal `../../cc12_steps.json` and `../../cc12_steps_update.json`, and
  `registration.json`. The package tree it names, `8c8292b221970d7f7188aec01bf900b293257e1b`, was never on `main`, so
  `scripts/check_premerge_receipts.py` would refuse it: the run is void for that reason too.
