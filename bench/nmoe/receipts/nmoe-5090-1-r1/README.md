# `nmoe-5090-1-r1`: lane NMOE's box, DROP_TRAILS

One rented NVIDIA GeForce RTX 5090 (32 GB), launched on 2026-12-23 from `0831b72d71d9509921b23c93705fec606ed37091`, the head of `registration/nmoe`.
The installed code, pins and digests are in `launch.json`, and what the launcher recorded about the registration is in
`registration.json`.

An earlier box, `nmoe-5090-1`, was created and did not start: the connection that would have started its job timed out. Nothing was
installed or measured on it. The plan allows a retry id for that case and no other.

- `verdict.json`: the box's reading. `arm-*.json`: what each arm loaded and held.
- `passes/*.json.gz`: every answer with its text and score, compressed for this repository.
- Made-up values that the public questions give (`api-1913`, `api-8800`) are replaced by a note in
  angle brackets, because this repository's guard refuses such strings. No score depends on them.
- `*.log`: what each arm's process printed, the loader's lines included. `snapshot_hashes_*.json`: the digest of every downloaded file.
- `release-check.json`: written after the run by `bench/nmoe/nmoe_release.py`, not by the box. It compares the release's files, its
  list of experts and its rows with what is published.
- `SHA256SUMS`: the digests of every file. Those also in `STORE-ONLY.sha256` are in the receipt store alone: the passes as the box wrote
  them, uncompressed and unchanged.

The reading is in [`../../RESULTS-nmoe.md`](../../RESULTS-nmoe.md).
