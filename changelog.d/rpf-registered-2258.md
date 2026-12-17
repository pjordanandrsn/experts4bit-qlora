### RPF registered (#2258): route-plan reuse on the layer-major step, measured on OLMoE and Mixtral (bench, prereg and tests)

`bench/rpf/RPF-PREREG.md` registers lane RPF before any box: `E4B_ROUTE_PLAN_REUSE=1` against `0` on
OLMoE-1B-7B-Instruct and Mixtral-8x7B-Instruct, each in P140's configuration (expert offload,
`enable_fast_train(dgrad=True)`, `layer_major_step`, one RTX 5090). No package code changes.
- **P1 (STRICT):** every loss and adapter gradient is the same bytes under e4b's deterministic mode.
- **P2 (the licence):** the step saves at least the sync arithmetic's low end, 2.50 ms (OLMoE, 63 fewer host reads per
  step) or 5.06 ms (Mixtral, 127). S is reported against the arithmetic's band, not predicted.
- **P4 to P7:** peak memory within 16 MiB, no recompute that routes differently, the sync census and held-out loss.
- **Amendments, before any data.** Amendment 1 states the cross-lane registration rules: ids, retry ids, the cap and
  the strikes. Amendment 2 widens the self-pair band to [0.97, 1.03], from the day's RTX 5090 boxes, and asks a licensed
  gain to clear the box's own self-pair drift.

The kit (`bench/rpf/`) is lane RPR's by named substitutions: the family from the run id, the layer-major loop only, a
dry fixture cut from each family's real configuration. `tests/test_rpf_families.py` binds the reuse on tiny OLMoE and
Mixtral models through the real loader and checkpoint; `tests/test_rpf_kit.py` checks the reducer's self-test, the
staged pin, the family table, the driver's refusals, the manifest templates and that the kit's bars equal the
registration's. No run is authorized by this: a paid box needs an owner line on #2258.
