### RPX results (#2252): route-plan reuse stays byte-identical at `moe_group=4` (P1 HELD), and its saving there shrinks far less than the reads it removes (P2 FALSIFIED)

- **`bench/rpx/RESULTS-rpx.md` reads lane RPX's one RTX 5090 box, `rpx-5090-1`: VALID.** It ran P140's configuration
  (Qwen3-30B-A3B under expert offload, `enable_fast_train(dgrad=True)`, P140's recipe) under `layer_major_step` with
  `E4B_ROUTE_PLAN_REUSE` off and on at `moe_group` 1 and 4, every arm presented twice inside each training step.
  - **P1 HELD:** under e4b's deterministic mode, route-plan reuse leaves `moe_group=4`'s losses and adapter gradients the
    same bytes, and the `moe_group=1` control reproduces its own identity.
  - **P2 FALSIFIED:** route-plan reuse saves 0.71 s a step at `moe_group=1` and 0.49 s at `moe_group=4`, a retention rho of
    0.6833 and 0.6894 against a bar of 0.60, where its own per-read model predicted 0.246. Its saving shrinks far less
    than the reads it removes (191 to 47 a step); no mechanism is claimed.
  - **P3 MULTIPLICATIVE:** the interaction I = 0.9832 and 0.9999; on this box the two gains multiply. The speed ratios
    behind it are in the RESULTS file, as measured on this box's wall, and are not a recommendation to combine.
  - **P4 and P5 HELD:** 0.4346 MiB more peak at `moe_group=4`, against 16 MiB; no recompute routed differently.
  - This box's flag-off step (3.6 s) is a slow host's; route-plan reuse's own lane found its gain host-dependent.
- **No claim row, STATUS clause, README sentence or docstring.** The registration grants no STATUS clause, and
  documents turning both levers on together only after both lanes' own verdicts allow each lever; route-plan reuse's
  own lane read its speed P2 UNTESTED. The one claim row it allows is withheld with them, because the change-impact
  contract requires `docs/STATUS.md` to move with any new row. No default moves.
- **The box's directory, byte-identical to the receipt store** with `tc1/` flattened and no links, is under
  `bench/rpx/receipts/rpx-5090-1/`. Its store-only files are listed in `STORE-ONLY.sha256`.
- **`tests/test_rpx_results.py` re-derives the verdict** byte for byte from the committed receipts, checks the licence
  quotes against the registration, and checks the kit and the staged copies against the tree.
- **This pull request also carries the lane's registration, Amendment 1 and kit**, byte-identical to `registration/rpx`
  at `6f2d3a66`.
