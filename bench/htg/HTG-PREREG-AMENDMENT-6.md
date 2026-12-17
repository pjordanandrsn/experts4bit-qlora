# HTG, Amendment 6 (2026-12-16, before its box starts): Amendment 5's re-ask, on the fixed code

A sibling of `HTG-PREREG.md` and its earlier amendments, none of which is edited. No bar moves.

Amendment 5's box `htg4k-h100nvl-1` stopped placement B at its first standalone process, in arm R:
`gnf4_gemv_nf4_grouped rejected the call (rc=-1)`. The native CPU kernels take at most 512 groups per call, and the
hybrid path's DRAM bus handed them more at 4,096 tokens (#2203). The defect predates the lane and does not depend on the
arm. P1, P2 and P3 read VOID for that box; placement A's cells and P4 and P5 read HELD.

The registration allows one re-ask of a VOID measurement by amendment. This is it.

- **The fix it runs on:** #2207, which calls the CPU kernels in chunks of at most 512 groups. Its tests show this
  byte-identical to one call wherever one call is allowed. The box installs a commit that holds Amendment 5's harness and
  that fix, before either merges, under the pre-merge rule. Its result is cited only after both are on `main` with green
  CI.
- **The box:** `htg4k-h100nvl-2`, one H100 NVL, the 4,096-token fixture, Amendment 5's predictions and bars unchanged,
  all ten processes, read on its own.
- **What it licenses:** as Amendment 5 states. If it reads P1 to P5 all HELD, the 4,096-token reading holds on Hopper
  with both placements. A VOID here closes the re-ask; there is no second one.
- **Cost:** worst case 10.35 USD (2.5 h at 3.50 USD/h plus 80 GB at 0.02 USD/GB). The owner line is on #2191.
