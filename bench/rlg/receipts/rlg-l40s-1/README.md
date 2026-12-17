# `rlg-l40s-1`: lane RLG's first Ada box (NOT_RUN: refused at the launcher's pre-flight; nothing installed, nothing measured)

[Amendment 2](../../RLG-PREREG-AMENDMENT-2.md)'s L40S box ([`RLG-PREREG.md`](../../RLG-PREREG.md), #2211), on
2026-12-16. The launcher rented one L40S at 21:38:39Z from the launch commit `b3ca0f93`, the head of the protected
branch `registration/rlg-a2`. Its pre-flight then measured the host's download rate from the model hub's CDN at
5.4 MB/s against its 20 MB/s gate, refused the host, never ran the lane's command, and destroyed the instance at
21:45:23Z. The launcher records the run as NOT_RUN. Cost: USD 0.066, against Amendment 2's worst case of USD 3.60.

- **Nothing was installed or measured.** The box directory the runner writes was never created, so there is no
  tripwire line, no forensics, no log, no receipt and no verdict. This record reads nothing.
- **A strike, not a reading.** A box that ends without its eleven receipts for a reason outside the kit (here a host
  fault) is one of the registration's two strikes. [Amendment 3](../../RLG-PREREG-AMENDMENT-3.md) named the one
  further rental the rule allows, [`rlg-l40s-2`](../rlg-l40s-2/README.md), before it started; that box read the L40S
  reading with its eleven receipts.
- **Registration record:** `registration.json` is the launcher's record of the registration the box was launched
  under. It names `bench/rlg/RLG-PREREG.md` as `merged` on `main`, the launch commit and its package tree, `95f594cf`;
  `scripts/check_premerge_receipts.py` finds both on `main`.

## What is here and what is not

`SHA256SUMS` lists all 8 files the receipt store holds for this run. Only `registration.json` is committed. The other 7
are the launcher's own files (its receipt, its guard's record and log, the heartbeat, the instance record, the
known-hosts entry and the teardown proof). They name the provider's instance, offer, machine and ssh endpoint, so they
stay in the receipt store, and `STORE-ONLY.sha256` lists each at the same sha256. The pre-flight's measurement and the
cost above are read from the launcher's receipt there.

- **No identifiers:** no file here names an instance, an offer, a machine, a host name, an endpoint or the GPU's UUID.
