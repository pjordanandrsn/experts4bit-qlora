### RPA registered (#2271): where does route-plan reuse's gain come from, the host read or the device-side plan build? With its kit (bench and tests only)

Lane RPA splits RPR's step-time gain (`E4B_ROUTE_PLAN_REUSE=1`, #2248) on P140's configuration (Qwen3-30B-A3B, experts
offloaded, `enable_fast_train(dgrad=True)`, `layer_major_step`, one RTX 5090) between the two things reuse removes from
each checkpoint recompute: the device-side plan build (the stable argsort, `order // k` and the per-expert count) and the
host read of the group sizes. No package code changes. No run has happened; none is authorized until #2271 carries an
owner line.
- **The registration** (`bench/rpa/RPA-PREREG.md`, committed alone before the kit on `registration/rpa`): four arms
  (`off`; `read_only`, where the recompute still builds the plan on the device and discards it; `build_only`, where it
  still reads fresh sizes and discards them; `on`), made in the box script by binding `fast.dispatch_plan` to a wrapper,
  never in the package; RPX's interleaved design; the shares of RPR's saving that each single removal recovers (P2 and
  P3, bars 0.50 and 0.25 on both draws), their additivity (P4, [0.80, 1.20]), byte identity of every arm under the
  deterministic mode (P1), and an in-box microbenchmark of the plan build at the real shapes (P7, REPORTING).
- **Amendment 1** (`bench/rpa/RPA-PREREG-AMENDMENT-1.md`, pushed alone after it): the base commit and package tree the
  registration names are not a pin; the box installs the lane head with current `main` merged in at launch.
- **The kit** (`bench/rpa/`): `rpa_run.sh` (RPX's runner with RPR's 92-test premise and a tripwire on the code the
  variants wrap), `rpa_box.py`, `rpa_reduce.py` (the rule, with self-tests), `rpa_manifest_template.json`, and
  `rpa_cpu_standin.py` (the CPU stand-in for grouped-nf4-gemm the tests use; never staged to a box).
- **Tests** (`tests/test_rpa_kit.py`): the self-tests; the bars, counts and order against the registration and the
  runner; the manifest template; every arm on e4b's shipped fused path on a CPU (the registered counts and work, and
  `off`'s bytes), three mutants, the source binding; and a CPU rehearsal of the real box script and reducer as processes
  (the reducer VOIDs it, as it must).
