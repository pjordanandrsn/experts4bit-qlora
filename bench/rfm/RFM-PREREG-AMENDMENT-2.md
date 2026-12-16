# RFM, Amendment 2 (2026-12-16, before its boxes start): the same reading on two other architectures

A sibling of `RFM-PREREG.md` and `RFM-PREREG-AMENDMENT-1.md`, neither of which is edited. No bar moves.

Box `rfm-5090-1` (RTX 5090, Blackwell, sm_120) read P1, P2 and P3 HELD (`RESULTS-rfm.md`). One card cannot separate the
route-flip structure from that card's arithmetic. This amendment registers two more boxes before they start:

- `rfm-h100nvl-1`: one H100 NVL (Hopper, sm_90).
- `rfm-l40s-1`: one L40S (Ada, sm_89).

- **The kit is box 1's:** `bench/rfm/` at the launch commit, box 1's own commit plus this amendment, so its kit files and package are
  byte-identical to box 1's (`a6b14f49`); the same model revision, fixture, four processes and reducer.
- **The predictions are the registration's and Amendment 1's, read on each box alone,** with the same bars and verdict
  rules.
- **What it licenses.** If both boxes read P1 to P3 HELD, the registration's licences may say they hold on Blackwell,
  Hopper and Ada. A box that reads a prediction FALSIFIED narrows that prediction's licence to the architectures where it
  held, and the difference is published at full volume. UNTESTED or VOID licenses nothing for that architecture.
- **Cost.** Worst cases from the launcher's estimate: 2.0 h at 3.50 USD/h plus 80 GB at 0.02 USD/GB, 8.60 USD, for the
  H100 NVL; 2.0 h at 1.00 USD/h plus the same download, 3.60 USD, for the L40S. The owner line is on #2199.
