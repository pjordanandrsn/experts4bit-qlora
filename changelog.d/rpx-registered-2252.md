### RPX registered (#2252): do route-plan reuse and `moe_group=4` stack on P140's layer-major step? With its kit (bench and tests only)

Lane RPX asks whether RPR (`E4B_ROUTE_PLAN_REUSE=1`, #2248) and XMB (`layer_major_step(moe_group=4)`, #2246) stack on
P140's configuration (Qwen3-30B-A3B, experts offloaded, `enable_fast_train(dgrad=True)`, P140's recipe and data, one RTX
5090), and whether RPR stays byte-identical at `moe_group=4`. No package code changes. No run has happened; none is
authorized until #2252 carries an owner line.
- **The registration** (`bench/rpx/RPX-PREREG.md`, committed alone before the kit on `registration/rpx`): the plan counts
  per arm (RPR removes 191 host reads a step at `g = 1` and 47 at `g = 4`); the retention rho = d_4 / d_1 of RPR's
  saving, which RPR's own model puts at 0.246 whatever a read costs and the product of the two gains at 0.645 to 0.935;
  P2 (HELD at or below 0.45 on both draws, FALSIFIED at or above 0.60); P1 (RPR's bytes at `g = 4` under the deterministic
  mode, with a `g = 1` control); XMB's gross checks; and a design that presents each arm twice inside every training
  step (a Williams order, draws swapping halves) so that the host's slow and fast spells fall on every arm alike.
- **The kit** (`bench/rpx/`): `rpx_run.sh` (XMB's runner under `bench/tc1/tc1_drive.sh` with RPR's environment and
  tripwire terms, a 136-test premise on the card), `rpx_box.py` (one process: the warm-up with both guards, the census,
  the interleaved speed run, the probe), `rpx_reduce.py` (the rule, with self-tests) and `rpx_manifest_template.json`.
- **Tests** (`tests/test_rpx_kit.py`): the self-tests; the bars, counts and order against the registration and the
  runner; the manifest template; and a CPU rehearsal that runs the real box script and the real reducer as processes on
  a tiny Qwen3-MoE (the reducer VOIDs it, as it must).
