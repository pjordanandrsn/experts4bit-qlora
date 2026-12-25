# `cc12-5070-1`: lane CC12's RTX 5070 12 GB, READ

One server with one RTX 5070 and no screen, on 2026-12-24, from `d409e9df33686ed015dee0ff86979568a5d6977d`, the head of `registration/cc12`.
The reading is in [`../../RESULTS-cc12.md`](../../RESULTS-cc12.md).

- `verdict.json`: the box's own reading, made by `cc12_reduce.py`.
- `pins.json`: the installed versions, the card, its link speed. `registration.json`: what was recorded about the registration at the start.
- `events/<arm>.jsonl`: every load, evaluation and step with its memory peaks, micro-batches, seconds and copy counts.
- `processes.jsonl`: each arm's process, with its host memory and what the whole card held. `summary.txt`: the box's order of work.
- `card_<arm>.txt.gz`: one line a second of clocks, temperature, slow-down reasons, memory in use and power.
- `logs/<arm>.log`: what the trainer printed. Its held-out losses are no reading of quality: the largest micro-batches were trained out of
  their order, and no run was made to its end.
- `SHA256SUMS`: the digests of every file. The ones also in `STORE-ONLY.sha256` are of files kept elsewhere: the card samples before they
  were compressed, and the box's step table, which equals `../../cc12_steps.json`.
