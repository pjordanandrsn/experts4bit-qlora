# TPEAK, Amendment 1 (2026-12-16, before its boxes start): the census on Hopper and Ada

A sibling of `TPEAK-PREREG.md`, which is not edited. No bar, arm, bracket rule or decision rule moves.

Box `tpeak-5090-1` (one RTX 5090, Blackwell) read P0 FALSIFIED (fd8 153,872,000 B and f32a8 627,367,040 B over their
bars; fd32 under), P1 to P6 HELD, R1 KEEP and R2 NO CHANGE. Part of fd8's shortfall is two 8,519,680-byte blocks, the
size of torch 2.8's default cuBLAS workspace off sm_90; on sm_90 that default is larger. One card cannot separate the
census from the card. This amendment registers the same nine-arm census on two more architectures, before the boxes
start, each read on its own:

- `tpeak-h100nvl-1`: one H100 NVL (Hopper, sm_90).
- `tpeak-l40s-1`: one L40S (Ada, sm_89).

- **The kit** is the registration's launch commit (`09f915c8`) plus this file: the same `bench/tpeak/` kit, model,
  fixture, arms, pins (grouped-nf4-gemm at b4c44dbf, and f0f78573 beside it for the pre-#594 arms), brackets and
  reducer. P0's bars are the registration's byte numbers, unchanged on every card.
- **What it licenses.** Per box, in the registration's words. P0 on these cards says whether
  `estimate_qlora_footprint` covers the peak there; any P0 FALSIFIED names its missing items from that box's live set,
  as the registration requires, and feeds the estimator fix (#2225) without changing its bars. R1 and R2 are read per
  box; a different R1 or R2 on one card is published beside `tpeak-5090-1`'s and decides nothing alone.
- **Pre-flight refusals.** A box refused at the launcher's pre-flight with nothing installed (`NOT_RUN`) may be
  replaced once by the same name with `-2` on the same terms.
- **Cost.** Worst cases from the launcher's estimate: the H100 NVL box 8.60 USD (2.0 h at 3.50 USD/h plus 80 GB at 0.02
  USD/GB); the L40S box 3.60 USD (2.0 h at 1.00 USD/h plus 80 GB). The owner line is on #2213.
