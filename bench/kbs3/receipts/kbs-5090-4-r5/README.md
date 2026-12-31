# `kbs-5090-4-r5`: the repeat of lane KBS on the commits that go out, any processor

One rented NVIDIA GeForce RTX 5090 (32 GB), run on 2026-12-30 from `8be1942d62f66cf07865860bd6648179599cc5d8`, on `release/0.61.0-draft`. The reading is in
[`../../../kbs/RESULTS-kbs.md`](../../../kbs/RESULTS-kbs.md).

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
| `plan.json`, `kbs_host.json` | the plan's digest, and whether the host is of the plan's class at its start and at its door. It is not: its core is faster |
| `kbs_three.json` | the first machine and both boxes side by side, and what they say together, by amendment 3 and by the first plan alone |
| `summary.txt`, `versions.txt`, `tokens.json.gz`, `ds_manifest.json` | the box's log, its packages, its rows |

**Changed here:** the four draws lack three fields of `env.host` that name the rented machine (the card's id, the rental's and the container's), and files over 30 kB are packed.
`plan.json` is what the launcher wrote down before it rented, unchanged: the plan's path, commit and digest. It is not a `registration.json`, because the plan was published on the release's
branch and not on one of its own, so `scripts/check_premerge_receipts.py` does not read it. Seven logs, what each process printed, are not here. `STORE-ONLY.sha256` lists the digests of all these 19 files as the box wrote them; the originals are kept, not published.
`SHA256SUMS` lists the 44 files that are here. The plan's rule that all draws share one host and card was judged on the originals.

Unpacked, `python bench/kbs4/kbr_reduce.py score draws --plan bench/kbs/KBS-PREREG-AMENDMENT-3.md` writes the same `kbr_verdict.json`, byte for byte.
