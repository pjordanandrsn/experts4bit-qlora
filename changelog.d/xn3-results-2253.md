### XN3 results (#2253): at 12 draws an arm, `moe_group = 2` raises the held-out loss by a real amount not placed against the 0.02 bar (SHIFT_UNSIZED); `g = 4` is UNRESOLVED

- **`bench/xn3/RESULTS-xn3.md` reads lane XN3's spare, `xn3-5090-2`** (one RTX 5090). It re-drew lane XMB's held-out
  check with 12 draws at each `moe_group` in {1, 2, 4} on P140's configuration (Qwen3-30B-A3B under expert offload,
  `enable_fast_train(dgrad=True)`, `layer_major_step`), every draw from the same snapshot, seeds and micro-batches.
  - **`g = 2` against `g = 1`: SHIFT_UNSIZED.** The mean held-out loss is 0.0142 higher (95% interval 0.0004 to
    0.0280): a real gap that cannot be placed against XMB's 0.02 bar. The answer to #2253 is REAL_UNSIZED, and #2253 stays
    open.
  - **`g = 4` against `g = 1`: UNRESOLVED.** 0.0109 higher (95% interval -0.0044 to 0.0262). XMB's two-draw gap of
    0.0028 at `g = 4` is not borne out at 12 draws.
  - **`g = 4` against `g = 2`: NOT_DISTINGUISHED,** so the non-monotonic pattern #2253 named is not supported.
  - Reported: a draw's standard deviation is 0.0168 (95% interval 0.0135 to 0.0221). The two draws with the
    deterministic token gather still differ, so the gather's atomics are not the only source of that variation.
- **The first box, `xn3-5090-1`, is VOID** under the registration's launch clause: #2261 moved `main`'s package tree while
  it ran. Amendment 1 (`bench/xn3/XN3-PREREG-AMENDMENT-1.md`) records this and pins the spare to `main`'s new tree. The
  void box's numbers are reported beside the spare's, not read, and its `registration.json` is kept in the receipt store
  only.
- **No claim row, and no STATUS clause on XN3's licence:** the registration grants none. **`docs/STATUS.md`:** by the
  maintainer's ruling on #2272, the layer-major sentence no longer says `moe_group=4`'s held-out loss is "within 0.0028".
  It now says "within XMB's 0.02 bar on its two draws an arm" and points to XN3's 12-draw reading. XMB's claim row,
  RESULTS file and the README are unchanged.
- **Both boxes' directories, byte-identical to the receipt store**, are under `bench/xn3/receipts/`. Their store-only
  files are listed in each `STORE-ONLY.sha256`.
- **`tests/test_xn3_results.py` re-derives both verdicts** from the committed receipts: byte for byte on Linux, and off
  Linux only the interval ends may differ, within 1e-12. It also checks the licence quotes against the registration and
  Amendment 1, the kit and the staged copies against the tree, and that XMB's claim row is unchanged.
- **This pull request also carries the lane's registration, Amendment 1 and kit**, byte-identical to `registration/xn3`
  at `c0e92fee`.
