# `kbl-5090-2`: lane KBL's second box

One rented NVIDIA GeForce RTX 5090 (32 GB), run on 2026-12-25 from `d152843ba525eef7d0a6e62087ad8a2f731d06d9`, the head of `registration/kbl`. The reading is in
[`../../RESULTS-kbl.md`](../../RESULTS-kbl.md).

| file | what it is |
|---|---|
| `draws/kbl_verdict.json` | the box's own verdict |
| `draws/<arm>-<draw>.json.gz` | each draw: every step's time, micro-batch marks, layers kept, losses, memory, versions |
| `draws/gate-*.json`, `draws/grad_gate-*.json` | the gradient checks: each process's record of itself, and the comparison |
| `draws/clock-*.json`, `draws/gpuclk-*` | the card's clock during each draw, judged and raw |
| `draws/*_profile.json.gz` | the profile of the last three steps |
| `draws/box.json`, `burn.json`, `*-started.txt` | the host, the card's test, and the order that ran |
| `summary.txt`, `versions.txt`, `tokens.json.gz`, `ds_manifest.json` | the box's log, its packages, its rows |

**Changed here:** the four draws lack three fields that name the rented machine (`env.host`: `uuid`, `vast_instance_id`, `container_host`), and files over 30 kB are packed.
Seven logs, what each process printed, are not here. `STORE-ONLY.sha256` lists the digests of all these 20 files as the box wrote them; they are in the private receipt store.
`SHA256SUMS` lists the 34 files that are here. The plan's rule that all draws share one host was judged on the originals.

Unpacked, `python bench/kbl/kbl_reduce.py score draws` writes the same `kbl_verdict.json`, byte for byte.
