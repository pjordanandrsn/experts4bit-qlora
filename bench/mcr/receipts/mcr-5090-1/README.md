# `mcr-5090-1`: MCR's first box, UNTESTED

One rented NVIDIA GeForce RTX 5090 (32 GB), launched on 2027-01-01 from `bf0b3c543f09b5f6fb738c08a47cffeb841d8b20`, the head of `registration/mcr`.
The installed code, pins and digests are in `launch.json`. `registration.json` names the registration the box ran from: the
launcher recorded the path, the commit and the branch when it rented the box, and the digest of the plan and the tree of the
package were read from that commit for this folder.

This box ran the plan as first registered: all 500 MATH-500 items at a limit of 1,024 new tokens. `mcr_ids.registered.json` is the
item list it ran, and `launch.json` names its digest as `more_sha256`. [Amendment 1](../../MCR-PREREG-AMENDMENT-1.md) changed that
list and that limit afterwards, so this evidence reduces only with the two as they were (`tests/test_mcr_results.py` does it).
More than 10% of the original's MATH-500 answers were cut off by the limit, and the cut was not made.

- `verdict.json`: the box's reading. `arm-orig256.json`: what the arm loaded and held.
- `passes/*.json.gz`: every answer with its text and score, compressed for this repository. `repeat-*` are the original's second
  answers to the first 64 items of each new test.
- `*.log`: what the arm's process printed, the loader's lines included. `snapshot_hashes_original.json`: the digest of every downloaded
  file of the model.
- `SHA256SUMS`: the digests of every file. Those also in `STORE-ONLY.sha256` are in the receipt store alone: the passes as the box wrote
  them, uncompressed and unchanged, and the launcher's own record of the registration, which has the path, the commit and the
  branch alone.

The reading is in [`../../RESULTS-mcr.md`](../../RESULTS-mcr.md).
