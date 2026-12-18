### XNF results (#2269): under the fp32 router, `moe_group`'s held-out shift reads NOISE at `g = 2` and `g = 4` (VANISHES); the attribution to the router is NOT_SHOWN (bench and tests only)

- **`bench/xnf/RESULTS-xnf.md` reads lane XNF's one box, `xnf-5090-1`** (one RTX 5090). On P140's configuration
  (Qwen3-30B-A3B under expert offload, `enable_fast_train(dgrad=True)`, `layer_major_step`), it drew XMB's held-out check
  12 times at each `moe_group` in {1, 2, 4} under lane FRL's fp32 router, then 12 rounds of a bf16-router control at `g` =
  1 and 4 on the same box. Every draw started from the same snapshot, seeds and micro-batches.
  - **Under the fp32 router, both answers are VANISHES.** At `g = 4` the held-out gap against `g = 1` is -0.0035 (95%
    interval -0.0128 to 0.0058); at `g = 2` it is -0.0014 (-0.0109 to 0.0082). Both read NOISE: no shift is found, and
    each 90% interval lies inside the 0.02 bar.
  - **The bf16 control read NOISE too:** +0.0074 at `g = 4` (95% interval -0.0015 to 0.0162), so this box did not show
    the bf16 router's shift.
  - **The interaction at `g = 4` reads REDUCED** (0.0108, standard error 0.0062), **but the attribution to the router is
    NOT_SHOWN**, because the control's shift does not hold. The registration says NOT_SHOWN is not evidence against the
    router.
  - Reported only: the fp32 router's `g = 1` held-out mean is 0.0119 above the bf16 router's, which the registration
    treats as a different model numerically, not a reading.
- **No claim row, no STATUS clause and no default move:** the registration grants none for this reading. Nothing here
  says the fp32 router should be used with `moe_group`; that would need its own lane. `moe_group` stays opt-in, and the
  fp32 router stays a bench switch.
- **The box's directory**, byte-identical to the receipt store, is under `bench/xnf/receipts/xnf-5090-1/`. Its
  store-only files are listed in `STORE-ONLY.sha256`.
- **`tests/test_xnf_results.py` re-derives the verdict** from the committed receipts: byte for byte on Linux, and off
  Linux only the interval ends may differ, within 1e-12. It also checks the licence rows and every quotation against the
  registration, the kit and the staged copies against the tree, and that no claim row or STATUS clause names XNF.
- **This pull request also carries the lane's registration and kit**, byte-identical to `registration/xnf` at
  `9f125fb5`.
