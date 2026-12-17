# `htg4k-mixtral-h100nvl-2`: Amendment 11's Mixtral box at 4,096 tokens (NOT_RUN: refused at the launcher's pre-flight; nothing installed, nothing measured)

[Amendment 11](../../HTG-PREREG-AMENDMENT-11.md)'s H100 NVL box ([`HTG-PREREG.md`](../../HTG-PREREG.md),
[Amendment 7](../../HTG-PREREG-AMENDMENT-7.md), #2191), on 2026-12-16. The launcher rented one H100 NVL at 18:01:09Z
from the launch commit `cf4f3f1f`, the head of the protected branch `registration/htg-a11`. Its pre-flight then found 25
GB of free disk on `/root`, where its check requires 110 GB (220 GB were ordered), refused the host, never ran the
lane's command, and destroyed the instance at 18:05:51Z. The launcher records the run as NOT_RUN. Cost: USD 0.005,
against the amendment's worst case of USD 10.75.

- **Nothing was installed or measured.** The box directory the runner writes was never created, so there is no tripwire
  line, no forensics, no log, no receipt and no verdict. This record reads nothing.
- **Replaced before the next box.** [Amendment 12](../../HTG-PREREG-AMENDMENT-12.md) named the box that takes its
  reading, [`htg4k-mixtral-h100nvl-3`](../htg4k-mixtral-h100nvl-3/README.md), before it started, and says of this one:
  "Its receipt is `NOT_RUN` (0.005 USD) and holds no measurement; it reads nothing and licenses nothing."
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
