# `kbr-5090-1-r2`: lane KBR's box

One rented NVIDIA GeForce RTX 5090 (32 GB), run on 2026-12-25 from `07a86473883dde11b739203430770ab9b3f340a5`, the head of `registration/kbr`. The reading is in
[`../../RESULTS-kbr.md`](../../RESULTS-kbr.md).

| file | what it is |
|---|---|
| `draws/kbr_verdict.json` | the box's own verdict |
| `draws/<arm>-<draw>.json.gz` | each draw: every step's time, counts, micro-batch marks, layers kept, losses, memory, versions |
| `draws/start-*.json` | each process's environment, written before it began |
| `draws/gate-*.json`, `draws/grad_gate-*.json` | the gradient checks: each process's record of itself, and the comparison |
| `draws/clock-*.json`, `draws/gpuclk-*` | the card's clock during each draw, judged and raw |
| `draws/*_profile.json.gz` | the profile of the last three steps |
| `draws/box.json`, `burn.json`, `*-started.txt` | the host, the card's test, and the order that ran |
| `card-tests.log` | the end of the log of the kernels' own tests, run on the card before the model was fetched |
| `summary.txt`, `versions.txt`, `tokens.json.gz`, `ds_manifest.json` | the box's log, its packages, its rows |

**Changed here:** the four draws lack three fields of `env.host` that name the rented machine (the card's id, the rental's and the container's), and files over 30 kB are packed.
Seven logs, what each process printed, are not here. `STORE-ONLY.sha256` lists the digests of all these 20 files as the box wrote them; the originals are kept, not published.
`SHA256SUMS` lists the 42 files that are here. The plan's rule that all draws share one host and card was judged on the originals.

Unpacked, `python bench/kbr/kbr_reduce.py score draws` writes the same `kbr_verdict.json`, byte for byte.
