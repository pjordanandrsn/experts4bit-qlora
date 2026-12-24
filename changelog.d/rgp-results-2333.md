### Lane RGP's reading: `route_group=4` is the ungrouped step to the byte on an RTX 5090, and no faster there (#2333)

- On Qwen3-30B-A3B with offloaded experts, `layer_major_step(..., route_group=4)` equalled `moe_group=1` in every loss, gradient, route and
  final adapter for four deterministic steps (P1 HELD). It saved the 144 syncs a step it was built to save, at no extra peak memory, and
  the step took the same time (P2 FALSIFIED): measured, no gain on that host, so the option is being removed.
- `moe_group=4` made the same number of syncs and was faster, so on this host its speed does not come from the saved reads; it runs the
  micro-batches' MoE block as one, which is also what changes the routes. A slower host was not measured. `bench/rgp/RESULTS-rgp.md`.
