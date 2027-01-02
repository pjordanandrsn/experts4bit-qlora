# `mcr-5090-3`: MCR's third box, RECOVER

One rented NVIDIA GeForce RTX 5090 (32 GB), launched on 2027-01-01 from `4b2845d46fab274f0f4004d27bf7faf4049fe4d6`, the head of `registration/mcr-a2`.
The installed code, pins and digests are in `launch.json`, and what the launcher recorded about the registration is in
`registration.json`.

This box ran [Amendment 2](../../MCR-PREREG-AMENDMENT-2.md), the reading named `code`: both arms on two code tests of items that no
box had read, 2,077 of LeetCode's Easy and Medium problems at a limit of 1,024 new tokens and the 474 MBPP problems outside the split
that the second box read. `mcr_ids_code.json` is their list, and `launch.json` names its digest as `more_sha256`. The second box,
[`mcr-5090-2`](../mcr-5090-2/README.md), had left the code family unclear. Math was not read again.

- `verdict.json`: the box's reading. `arm-orig256.json` and `arm-razor128.json`: what each arm loaded and held.
- `passes/*.json.gz`: every answer with its text and score, compressed for this repository. `repeat-*` are the original's second
  answers to the first 64 items of each new test.
- `*.log`: what each arm's process printed, the loader's lines included. `snapshot_hashes_original.json`: the digest of every downloaded
  file of the model.
- `SHA256SUMS`: the digests of every file. Those also in `STORE-ONLY.sha256` are in the receipt store alone: the passes as the box wrote
  them, uncompressed and unchanged.

The reading is in [`../../RESULTS-mcr.md`](../../RESULTS-mcr.md).
