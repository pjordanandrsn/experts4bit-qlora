# `cc12-5070u-1`: lane CC12's Amendment 1, one RTX 5070 12 GB, READ

One server with one RTX 5070 and no screen, on 2026-12-25, from `c5f78b6e46e0097a0be15c67e2aa3c021c54b1e4`, the head of `registration/cc12`
at the time. It ran only the arm `long_auto`, on the package with #2362. The reading is in [`../../RESULTS-cc12.md`](../../RESULTS-cc12.md).

- `verdict.json`: the box's own reading, made by `cc12_reduce.py`: step 43 and the whole recipe, apart.
- `pins.json`: the installed versions, the card, its link speed. `registration.json`: what was recorded about the registration at the start.
- `events/long_auto.jsonl`: every load, evaluation and step with its memory peaks, micro-batches, seconds and copy counts, and the calls of
  the loss in their order. The step that ran out of memory has no list of calls: it did not finish.
- `processes.jsonl`: the arm's process, with its host memory and what the whole card held. `summary.txt`: the box's order of work.
- `card_long_auto.txt.gz`: one line a second of clocks, temperature, slow-down reasons, memory in use and power.
- `logs/long_auto.log`: what the trainer printed. Its held-out losses are no reading of quality.
- `SHA256SUMS`: the digests of every file. The ones also in `STORE-ONLY.sha256` are of files kept elsewhere: the card samples before they
  were compressed, and the box's two step tables, which equal `../../cc12_steps.json` and `../../cc12_steps_update.json`.
