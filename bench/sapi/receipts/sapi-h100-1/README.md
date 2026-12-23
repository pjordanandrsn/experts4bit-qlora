# `sapi-h100-1`: lane SAPI's one box, STOP_NO_GAIN

One rented NVIDIA H100 PCIe (80 GB), launched on 2026-12-23 from `5d969cce54d0437b2c3c0e90a10ba5292e00a3c9`, the head of
`registration/sapi`. The installed code, pins and digests are in `launch.json`. The box ran every stage and exited 0. It cost USD 4.34
against a worst case of USD 7.60, and its removal was proven.

- `verdict.json`: the box's reading. `train-*.json`: both training runs, step by step. `stack.json`: the stack check.
- `passes/*.json.gz`: every answer with its text and score, compressed for this repository.
- Two made-up values that the public dataset's questions give, a UUID (`api-1913`) and an IP address (`api-8800`), are replaced by a note
  in angle brackets in the API passes, because this repository's guard refuses such strings. No score depends on them.
- `SHA256SUMS`: the digests of every file. Those also in `STORE-ONLY.sha256` are in the receipt store alone: the passes as the box wrote
  them, uncompressed and unchanged, and the three logs.

The reading is in [`../../RESULTS-sapi.md`](../../RESULTS-sapi.md).
