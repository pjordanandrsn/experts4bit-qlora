### Skip the down projection's forward in the checkpoint recompute (`E4B_DOWN_SKIP=1`, opt-in, default off)

Under gradient checkpointing each MoE layer's fused training forward runs twice, and the recompute's output is never
read: the backward needs the layer's saved tensors, not its value. With `E4B_DOWN_SKIP=1`, e4b's checkpoint
(`engines/ckpt_offload.py`, the default under `enable_fast_train`) skips three things in the recompute: the down
projection's frozen grouped GEMM, the `out + delta` add and the combine's forward. The recompute returns a NaN placeholder
(`engines/down_skip.py`). Gate/up and the down adapter's delta still run, because their backwards read what they save.
- **The backward:** the down gradient, the down adapter's gradient and the frozen projection's input gradient are the
  full path's bytes. The input gradient comes from grouped-nf4-gemm's own `FusedGroupedNf4.backward`, given the context
  its forward would have set. The routing-weight gradient is rebuilt as `g·delta + (dgrad·h) / w` in fp32. That equals
  the full path's value in exact arithmetic, but not its bytes, and it flows through the router into every gradient
  upstream. Byte-identical: every loss of the step, and, given the same incoming gradient, each layer's expert-adapter
  gradients (in a step, the last layer's). A routing weight of exactly zero raises `DownSkipZeroWeightError` at the end of
  the backward and turns the skip off.
- **The probe:** each module's first recompute runs under hooks. A saved tensor holding the placeholder's NaN, a
  non-floating tensor saved after the MoE block (a mask or indices), or NaN in the layer input's gradient that did not
  arrive from above, is a reader of the MoE output (a norm after the block, say). The findings are read when the backward
  ends: a reader raises `DownSkipProbeError` and those modules recompute in full from then on. Eligibility is never
  decided by model name.
- **Where it applies:** e4b's reentrant checkpoint, with or without its inputs in host memory, alone or with
  `E4B_ROUTE_PLAN_REUSE=1` and `layer_major_step(moe_group=g)`. It needs a grouped-nf4-gemm whose `fused_grouped_lora`
  composes as the module reproduces it (checked on the source; otherwise the full path runs, with the reason in
  `down_skip.STATS`). Hugging Face's checkpoint, layers kept out of checkpointing and the first forward run as before.
  With the flag off the checkpoint receives the function itself.
- **Tests** (`tests/test_down_skip.py`, a stand-in grouped kernel on the CPU; the real kernels on CUDA where installed):
  the identity above under both loops and XMB, offloaded and resident; one module byte-equal off the router path, for
  each route and dgrad choice, with the routing-weight gradient inside a float64-oracle bar on both paths; the probe,
  the zero weight, the refusals and the residency contract; mutants go red.
