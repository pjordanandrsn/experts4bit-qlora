# `hsr-5090-2`: lane HSR's five pairs

One rented NVIDIA GeForce RTX 5090 (32 GB), launched on 2026-12-24 from `eb72379df128004f46c8f691cd35113606271114`, the head of
`registration/hsr`. It ran all five pairs. Two boxes before it ended before any model was downloaded; the results page names them.

| file | what it is |
|---|---|
| `verdict.json` | the lane's reading: every answer scored again under SQLite 3.54.1 |
| `rescored.json` | the one answer whose score that changed, and why |
| `launch.json` | the check made in the run: code, pins, row digests, the try of the memory limit |
| `registration.json` | what was recorded about the registration at the launch |
| `train-<model>-<seed>.json.gz` | every step's loss, tokens, times and gradient norms, the held-out losses, the memory record |
| `loss-<model>-<seed>.json.gz` | the loss of each of the 2,304 reference answers |
| `passes/<model>-<seed>.json.gz` | every answer with its text and the box's own score |
| `*-untrained.json.gz` | the same two for each model with its adapter set to zero (800 answers) |
| `pair-<seed>.json`, `*.log` | the order and time of each pair, and what each process printed |
| `snapshot_hashes_*.json` | the digest of every downloaded file |
| `SHA256SUMS`, `STORE-ONLY.sha256` | the digests of every file; those in the second list are in the receipt store as the box wrote them, uncompressed |

The adapters are not here. Their digests are in the training records. The last adapters of seed 11 were kept for other work, and no line
of the verdict reads them.

The reading is in [`../../RESULTS-hsr.md`](../../RESULTS-hsr.md).
