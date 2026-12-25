# `kml-5090-1`: lane KML's box

One rented NVIDIA GeForce RTX 5090 (32 GB), run on 2026-12-25 from `ff5e18fa87385adccb2973588bd975852e728769`, the head of `registration/kml`. The reading is in
[`../../RESULTS-kml.md`](../../RESULTS-kml.md).

| file | what it is |
|---|---|
| `registration.json` | the plan's bytes and the package tree that the box installed, as the launcher wrote them |
| `draws/kml_verdict.json` | the box's own verdict |
| `draws/<arm>-<draw>.json.gz` | each draw: every step's time, micro-batch marks, losses, memory, versions |
| `draws/gate-*.json`, `draws/grad_gate-*.json` | the gradient checks: each process's record of itself, and the comparison |
| `draws/clock-*.json`, `draws/gpuclk-*` | the card's clock during each draw, judged and raw |
| `draws/*_profile.json.gz`, `draws/*.log` | the profile of the last three steps, and what each process printed |
| `draws/box.json`, `burn.json`, `*-started.txt` | the host, the card's test, and the order that ran |
| `summary.txt`, `versions.txt`, `tokens.json.gz`, `ds_manifest.json` | the box's log, its packages, its rows |

**Changed here:** the ten draws lack three fields that name the rented machine (`env.host`: `uuid`, `vast_instance_id`, `container_host`), and files over 30 kB are packed.
`STORE-ONLY.sha256` lists the digests of those files as the box wrote them; they are in the private receipt store. `SHA256SUMS` lists what is here. The plan's rule that all draws share
one host was judged on the originals.

Unpacked, `python bench/kml/kml_reduce.py score draws` writes the same `kml_verdict.json`, byte for byte.
