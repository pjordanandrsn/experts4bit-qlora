# `whole-exact-5090-1-r1`: e4b's fast path and its plain loop, each against fp32

One rented NVIDIA GeForce RTX 5090 (32 GB), run on 2026-12-26 from `6b8766e363e8a1edbe636cbbf60a59f58feea374`, the head of `registration/whole-dev`. The reading is in
[`../../RESULTS-wholeruns-fp32.md`](../../RESULTS-wholeruns-fp32.md).

| file | what it is |
|---|---|
| `exact.json` | the box's own verdict, with the 50 adapters furthest off in each process |
| `exact-<process>.json.gz` | the table of one process: for each expert's four adapters the size of its gradient in fp32, the three distances, and the expert's tokens |
| `exact-<process>-gate.json` | the registered gradient check of the same process |
| `proof.json`, `torch.json`, `packages-e4b.json` | the installed files against their commits, torch's build, all packages |
| `machine.json` | the card, the memory and the disk |
| `registration.json` | the registered plan and the package tree that ran |

**Changed here:** the three tables are packed, and nothing else is. The logs are not here. `SHA256SUMS` lists every file.

Unpacked, `python bench/wholeruns/whole_exact.py read FOLDER` gives the same verdict. Means can differ in their last digit between Python versions.
