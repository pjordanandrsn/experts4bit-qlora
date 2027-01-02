# `mcr-5090-2`: MCR's second box, UNCLEAR

One rented NVIDIA GeForce RTX 5090 (32 GB), launched on 2027-01-01 from `768c06b1295fbbcf93c5586c9f4840a2cb4abe59`, the head of `registration/mcr-a1`.
The installed code, pins and digests are in `launch.json`. `registration.json` names the registration the box ran from: the
launcher recorded the path, the commit and the branch when it rented the box, and the digest of the plan and the tree of the
package were read from that commit for this folder.

This box ran the plan with [Amendment 1](../../MCR-PREREG-AMENDMENT-1.md): 250 MATH-500 items at a limit of 2,048 new tokens. The
first box, [`mcr-5090-1`](../mcr-5090-1/README.md), had left the cut untested.

- `verdict.json`: the box's reading. `arm-orig256.json` and `arm-razor128.json`: what each arm loaded and held.
- `passes/*.json.gz`: every answer with its text and score, compressed for this repository. `repeat-*` are the original's second
  answers to the first 64 items of each new test.
- `*.log`: what each arm's process printed, the loader's lines included. `snapshot_hashes_original.json`: the digest of every downloaded
  file of the model.
- `SHA256SUMS`: the digests of every file. Those also in `STORE-ONLY.sha256` are in the receipt store alone: the passes as the box wrote
  them, uncompressed and unchanged, and the launcher's own record of the registration, which has the path, the commit and the
  branch alone.

The reading is in [`../../RESULTS-mcr.md`](../../RESULTS-mcr.md).
