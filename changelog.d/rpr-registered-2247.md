### RPR registered (#2247): route-plan reuse measured on P140's layer-major step, with its kit (bench, prereg and tests)

`bench/rpr/RPR-PREREG.md` registers lane RPR before any box: `E4B_ROUTE_PLAN_REUSE=1` against `0` on P140's configuration
(Qwen3-30B-A3B, expert offload, `enable_fast_train(dgrad=True)`, one RTX 5090), under `layer_major_step` and the stock loop.
- **P1 (STRICT):** every loss and adapter gradient is the same bytes under e4b's deterministic mode. It is UNTESTED when the
  control does not reproduce itself.
- **P2 (the licence):** S_L >= 1.0029 for the layer-major step. The bar is the low end of the sync arithmetic: 191 fewer
  host reads per step, priced from TC1 amendments 10 and 12. The self-pairs must be within [0.997, 1.003]; outside them
  P2 is UNTESTED.
- **P3 to P7:** the stock loop's S_A (REPORTING), peak memory within 16 MiB, no recompute that routes differently, the
  sync census, and held-out loss.

The kit (`bench/rpr/`) is P140's by named substitutions. One process and one load run the warm-up, a sync census, eight
speed arms and the identity probe. Two USD 0 dry runs on the RTX A2000 read every count as registered, and P1 held.
`tests/test_rpr_kit.py` checks the reducer's 48 self-test cases, the staged pin, the driver's refusals, the manifest
template, and that the kit's bars equal the registration's. No run is authorized by this: a paid box needs an owner
line on #2247.
