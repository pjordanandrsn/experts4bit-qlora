# `rct-h100-1`: lane RCT's box, STOP_SQL

One rented NVIDIA H100 PCIe (80 GB), launched on 2026-12-24 from `5fd5ca1ca9a079c6a957b20ba462ecfff3add6cd`, the head of `registration/rct`.
The installed code, pins and digests are in `launch.json`, and what the launcher recorded about the registration is in
`registration.json`. It was the only box of the lane.

- `verdict.json`: the box's reading.
- `launch.json`: the check made in the run, with the digests of the encoded rows and the try of the memory limit. The check made before the
  weights were downloaded gave the same file, byte for byte.
- `train-sql.json`: every step's loss, gradient norm and learning rate, the held-out losses, the memory record and the fused path's record.
- `passes/cut-raw-sql.json.gz`: every answer with its text and score, compressed for this repository.
- `sql.log`: what the task's process printed. `snapshot_hashes_cut.json`: the digest of every downloaded file.
- `SHA256SUMS`: the digests of every file. The one also in `STORE-ONLY.sha256` is in the receipt store alone: the answers as the box wrote
  them, uncompressed.

There is no API file: by the plan that task is not started when the SQL reading rules WITHIN out. The adapter was not kept. Its digest is
in `train-sql.json`.

The reading is in [`../../RESULTS-rct.md`](../../RESULTS-rct.md). The whole model's receipts are in
[`../../../sapi/receipts/sapi-h100-1/`](../../../sapi/receipts/sapi-h100-1/README.md).
