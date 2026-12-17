### Route-plan reuse across checkpoint recomputation (`E4B_ROUTE_PLAN_REUSE=1`, opt-in, default off)

Under gradient checkpointing each MoE layer's fused training forward runs twice, and both runs build the same dispatch
plan from the router's top-k: a stable argsort, the source token of each sorted row, and the host-side group sizes and
expert ids that size the grouped kernels' launch. The last part is the one device-to-host read left in a fused MoE layer
pass (TC1 amendment 10). With `E4B_ROUTE_PLAN_REUSE=1`, e4b's checkpoint (`engines/ckpt_offload.py`, the default under
`enable_fast_train`) gives each checkpoint invocation its own scope: the checkpointed forward records each MoE call's plan
and the recompute takes it back instead of building it again (`engines/route_plan.py`; `engines/fast.py`'s plan moved
into `_dispatch_plan`, unchanged). The router still runs in the recompute, and every kernel reads the same values.
- **The check:** each reuse ORs "the recomputed top-k differs from the recorded one" into a device flag, read once when
  the backward finishes: one host read per backward in place of one per recomputed layer pass. A set flag raises
  `RoutePlanMismatchError` out of `backward()`, turns reuse off for the process, and asks for the step to be re-run; the
  retry builds every plan afresh. A recompute whose top-k has another shape never reuses.
- **What is held:** the permutation, the token rows, the host sizes and ids, and a one-byte-per-slot copy of the forward's
  top-k (at 128 experts), from the checkpointed forward until its recompute; never a staged expert weight. Nothing is held
  after the backward.
- **Where it applies:** e4b's reentrant checkpoint, with or without its inputs in host memory. Hugging Face's checkpoint
  (`E4B_CKPT_OFFLOAD=0`) and layers kept out of checkpointing build their plans as before. With the flag off the checkpoint
  receives the function itself and every plan is built as before.
- **Tests** (`tests/test_route_plan_reuse.py`, with a stand-in for the grouped kernel; CPU, and CUDA where available):
  - every recompute reuses its plan, and every loss and adapter gradient is the same bytes as with the flag off: under the
    stock loop and `layer_major_step`, offloaded and resident, in both checkpoint modes;
  - a recompute that routes differently raises from the backward, on the device's own backward thread too. That holds for
    every slot of every layer, for one layer only (first or last recomputed), for two slots swapped within one token, and
    for one slot. The retry matches the flag-off step;
  - without the device check, the same case raises nothing (the check binds);
  - nothing is retained after the backward;
  - the offload stagings and the NVMe stage guard's calls are unchanged.
- No speed is claimed here. Lane RPR (#2247) measures it on an RTX 5090 against P140's layer-major configuration.
