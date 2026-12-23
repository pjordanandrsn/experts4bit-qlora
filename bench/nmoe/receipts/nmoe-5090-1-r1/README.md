# `nmoe-5090-1-r1`: lane NMOE's box, UNKNOWN

One rented NVIDIA GeForce RTX 5090 (32 GB), launched on UNKNOWN from `UNKNOWN`, the head of `registration/nmoe`.
The installed code, pins and digests are in `launch.json`, and what the launcher recorded about the registration is in
`registration.json`.

An earlier box, `nmoe-5090-1`, was created and did not start: the connection that would have started its job timed out. Nothing was
installed or measured on it. The plan allows a retry id for that case and no other.

- `verdict.json`: the box's reading. `arm-*.json`: what each arm loaded and held.
- `passes/*.json.gz`: every answer with its text and score, compressed for this repository.
- `SHA256SUMS`: the digests of every file. Those also in `STORE-ONLY.sha256` are in the receipt store alone: the passes as the box wrote
  them, uncompressed and unchanged, and the logs.

The reading is in [`../../RESULTS-nmoe.md`](../../RESULTS-nmoe.md).
