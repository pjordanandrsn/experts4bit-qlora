### FRP results (#2297): under the fp32 router option, `moe_group=4` passes the held-out check on OLMoE-1B-7B, and the option is the bench switch byte for byte; its speed not read

- **`bench/frp/RESULTS-frp.md` reads lane FRP's box `frp-olmoe-5090-2`** (one RTX 5090, P140's recipe under expert
  offload, `layer_major_step`, 20 draws an arm; READ).
  - **Q1 PASSES:** with `enable_fp32_router` on, `moe_group=4` against `moe_group=1` reads NOISE: gap +0.00127, 90%
    interval -0.00127 to 0.00380, inside the 0.02 bar; the gross checks held (the warm-up guard's grouped step-0 losses
    equal the stock forward's at `g` = 2 and 4).
  - **Q2 BYTE_EQUAL:** the option's step-0 losses equal lane FRL's bench switch's at `g = 1` and `g = 4`, so lane XOF's
    OLMoE reading carries to the option.
  - **Q3 UNTESTED:** the option-on `g = 1` arms drifted 3.4 % between the run's halves (Amendment 1's self-pair bound is
    2 %), so the option's step-time cost and `moe_group=4`'s speed-up under it are not read.
- **Docs, as the registration's consequence grants:** the option's docstring and the layer-major docstring will say that
  `moe_group > 1` on OLMoE wants the fp32 router, with its cost not read, in a pull request right after this one (this
  one merges the package exactly as the box installed it). No default changes; no claim row.
- **The first box, `frp-olmoe-5090-1`,** stopped before any measurement: its package install did not finish within the
  runner's 2,400 s alarm. USD 0.701; the lane's spend is USD 1.234.
