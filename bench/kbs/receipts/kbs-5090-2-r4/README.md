# `kbs-5090-2-r4`: lane KBS's second box

One rented NVIDIA GeForce RTX 5090 (32 GB), run on 2026-12-25 from `1bbe9689b0edcc8a6883dfc239bb5654c5c4498b`, the head of `registration/kbs`. The reading is in
[`../../RESULTS-kbs.md`](../../RESULTS-kbs.md).

| file | what it is |
|---|---|
| `draws/kbr_verdict.json` | the box's own verdict |
| `draws/<arm>-<draw>.json.gz` | each draw: every step's time, counts, micro-batch marks, layers kept, losses, memory, versions |
| `draws/start-*.json` | each process's environment, written before it began |
| `draws/gate-*.json`, `draws/grad_gate-*.json` | the gradient checks: each process's record of itself, and the comparison |
| `draws/clock-*.json`, `draws/gpuclk-*` | the card's clock during each draw, judged and raw |
| `draws/*_profile.json.gz` | the profile of the last three steps |
| `draws/box.json`, `burn.json`, `*-started.txt` | the host, the card's test, and the order that ran |
| `card-tests.txt` | the end of the log of the kernels' own tests, run on the card before the model was fetched |
| `registration.json`, `kbs_host.json` | the registered plan's digest, and whether the host is of the plan's class at its start and at its door, judged before any comparison. It is not: its core is faster |
| `kbs_three.json` | the first machine and both boxes side by side, and what they say together, by amendment 2 and by the plan alone |
| `summary.txt`, `versions.txt`, `tokens.json.gz`, `ds_manifest.json` | the box's log, its packages, its rows |

**Changed here:** the four draws lack three fields of `env.host` that name the rented machine (the card's id, the rental's and the container's), and files over 30 kB are packed.
Seven logs, what each process printed, are not here. `STORE-ONLY.sha256` lists the digests of all these 16 files as the box wrote them; the originals are kept, not published.
`SHA256SUMS` lists the 44 files that are here. The plan's rule that all draws share one host and card was judged on the originals.

Unpacked, `python bench/kbs2/kbr_reduce.py score draws --plan bench/kbs/KBS-PREREG.md` writes the same `kbr_verdict.json`, byte for byte.
