# `htg4k-qwen36-l40s-1`: Amendment 7's Qwen3.6 box at 4,096 tokens (NOT_RUN: refused at the launcher's pre-flight; nothing installed, nothing measured)

[Amendment 7](../../HTG-PREREG-AMENDMENT-7.md)'s L40S box ([`HTG-PREREG.md`](../../HTG-PREREG.md), #2191), on
2026-12-16. The launcher rented one L40S at 17:10:08Z from the launch commit `d7e68dce`, the head of the protected
branch `registration/htg-a7`. Its pre-flight then measured the host's download rate from the model hub's CDN at 11.6
MB/s against its 20 MB/s gate, refused the host, never ran the lane's command, and destroyed the instance at 17:15:17Z.
The launcher records the run as NOT_RUN. Cost: USD 0.039, against the amendment's worst case of USD 4.10.

- **Nothing was installed or measured.** The box directory the runner writes was never created, so there is no tripwire
  line, no forensics, no log, no receipt and no verdict. This record reads nothing.
- **Replaced before the next box.** [Amendment 10](../../HTG-PREREG-AMENDMENT-10.md) named the box that takes its
  reading, [`htg4k-qwen36-l40s-2`](../htg4k-qwen36-l40s-2/README.md), before it started, and says of this one:
  "`htg4k-qwen36-l40s-1` reads nothing: no prediction is read from it, and it licenses nothing."
- **Registration record:** `registration.json` is the launcher's record of the registration the box was launched under.
  It names `bench/htg/HTG-PREREG.md` as `merged` on `main`, the launch commit and its package tree, `95f594cf`;
  `scripts/check_premerge_receipts.py` finds both on `main`.

## What is here and what is not

`SHA256SUMS` lists all 8 files the receipt store holds for this run. Only `registration.json` is committed. The other 7
are the launcher's own files (its receipt, its guard's record and log, the heartbeat, the instance record, the
known-hosts entry and the teardown proof). They name the provider's instance, offer, machine and ssh endpoint, so they
stay in the receipt store, and `STORE-ONLY.sha256` lists each at the same sha256. The pre-flight's measurement and the
cost above are read from the launcher's receipt there.

- **No identifiers:** no file here names an instance, an offer, a machine, a host name, an endpoint or the GPU's UUID.
