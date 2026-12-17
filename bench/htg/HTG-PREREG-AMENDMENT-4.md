# HTG, Amendment 4 (2026-12-16, before its boxes start): two boxes on other GPU architectures

A sibling of `HTG-PREREG.md` and its earlier amendments, none of which is edited. No bar moves.

Box `htg-5090-1` read P1 to P5 all HELD, and Amendment 3's replication box `htg-5090-2` runs on another RTX 5090. Both
are Blackwell (sm_120). This amendment registers two more boxes before they start, one on each of two other
architectures:

- `htg-h100nvl-1`: one H100 NVL (Hopper, sm_90).
- `htg-l40s-1`: one L40S (Ada, sm_89).

- **The kit is box 1's,** as Amendment 3 states it: the same `bench/htg/` kit and package, grouped-nf4-gemm at
  Amendment 1's pin, the same model revision, fixture, ten processes and reducer. The hybrid path calls the Triton
  grouped kernels directly on every architecture these boxes cover.
- **The predictions are the registration's, read on each box alone,** with the same bars and verdict rules. P4's bar
  is the size of a copy the change does not build; it does not depend on the card.
- **What it licenses.**
  - If both boxes read P1 to P5 all HELD, a pull request proposing `tokens` as the default may say the reading holds
    on Blackwell, Hopper and Ada.
  - A box that reads any prediction FALSIFIED keeps the default at `rows` on that architecture at least, and the
    difference is published at full volume.
  - A box that reads UNTESTED or VOID, with none FALSIFIED, licenses nothing for its architecture.
  - A box that cannot be rented (no offer at the ceiling) is not a result.
- **Cost.** Worst cases from the launcher's estimate: 2.5 h at 2.60 USD/h plus 80 GB at 0.02 USD/GB, 8.10 USD, for the
  H100 NVL; 2.5 h at 1.00 USD/h plus the same download, 4.10 USD, for the L40S. The owner line for them is on #2191.
