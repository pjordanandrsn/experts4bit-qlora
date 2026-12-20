### LIN results (#2242): at LR 2e-4 and 200 steps, the fan-in `A` draws end with a lower held-out loss than `normal` at r = 2 and a higher one at r = 8 and 16 (P5 FALSIFIED); the default stays `normal`

- **`bench/lin/RESULTS-lin.md` reads lane LIN's six study boxes.** Each is one H100 NVL; together they ran Qwen3.6-35B-A3B
  on the fused expert path for three draws × r ∈ {2, 4, 8, 16} × three seeds, 200 steps at `LR` 2e-4. All 36 runs are
  valid.
  - **P5 FALSIFIED.** Held-out loss at step 200, fan-in minus `normal` (mean over seeds): −0.32 at r = 2 (DIFFERENT,
    the fan-in draws better, where the registration predicted worse), no difference detected at r = 4, and +0.11 at
    r = 8 and r = 16 (DIFFERENT, worse). |Δ| is smaller at r = 16 than at r = 2, as predicted. By step 200, 27 of the
    36 runs sit above the untrained held-out loss, so these are gaps between runs past their best reading.
  - **P1 HELD** (the first backward's `B`-gradient RMS, `normal` over `fanin_normal`, is √(3·d_in)/r, the largest
    deviation 0.063 %), **P2u HELD**, **P6 HELD** (memory and step time the same across draws). **P1u FALSIFIED**
    (against `fanin_uniform`, 3 of 24 cells past 5 %). **P2 and P3 UNTESTED**: the two arms' k = a₁/a₂, the ratio of
    the clip factors at steps 1 and 2, never agree within 0.1 %, so no cell is gradeable; their reported values sit
    inside both bars.
- **Two claim rows**, as the registration grants: `e4b.train.lin.init-scale.qwen36.h100nvl.2026-12-20` (P1 to P3) and
  `e4b.train.lin.init-heldout.qwen36.h100nvl.2026-12-20` (P5). The default draw stays `normal`; a change of default
  would be a separate issue with its own registration.
- **Receipts** of the six study boxes and both pre-flights (`lin-pre-1`, on the reference loop, plan STOP; `lin-pre-2`,
  on the fused path, plan SIX), and `tests/test_lin_results.py`, which re-derives the verdict from them byte for byte.
  USD 32.00 for the study; USD 36.18 for the lane.
