### XFR results (#2255): the fp32 router removes at least half of grouped MoE dispatch's route flips (P2 HELD), but not all of them (P5 FALSIFIED)

- **`bench/xfr/RESULTS-xfr.md` reads lane XFR's one RTX 5090 box, `xfr-5090-1`.** It ran P140's configuration
  (Qwen3-30B-A3B under expert offload, `enable_fast_train(dgrad=True)`) at step 0 under `layer_major_step` at
  `moe_group` 1, 2 and 4, once with the stock bf16 router and once with lane FRL's fp32 router.
  - **P2 HELD:** at `g = 4` the fp32 router has 168 accumulated route flips against the bf16 router's 3,387, of 36,768
    decisions (r = 0.0496, exact 95% interval 0.0422 to 0.0579, bar 0.5). The registration expected FALSIFIED.
  - **P5 FALSIFIED:** under fp32, grouping still flips 627 decisions at `g = 2` and 168 at `g = 4`, though none on the
    replay's identical router inputs.
  - **P4 HELD:** the fp32 loss gap at `g = 4` is 0.00164, against 7.5e-3. No claim that the router causes the gap.
  - P0 held under both routers; the bf16 process reproduced XMB's warm-up losses byte for byte. P1 and P3 are reported.
- **No claim row and no STATUS clause:** the registration adds none. A later pull request proposing an fp32 router for
  `moe_group > 1` may cite the file.
- **The box's directory, byte-identical to the receipt store**, is under `bench/xfr/receipts/`. Its store-only files are
  listed in `STORE-ONLY.sha256`. The host is the one RPR's Amendment 1 excluded after it held no timing
  self-pair band; XFR times nothing, so no verdict depends on its speed.
- **`tests/test_xfr_results.py` re-derives the verdict** from the committed receipts: byte for byte on Linux, and off
  Linux with only four reported interval ends free to move in their last digits. It also checks the licence quotes
  against the registration and the kit and staged copies against the tree.
- **This pull request also carries the lane's registration and kit**, byte-identical to `registration/xfr` at
  `5d740b5c`.
