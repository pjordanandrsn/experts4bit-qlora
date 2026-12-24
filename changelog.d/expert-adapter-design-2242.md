### The expert adapter's design is selectable: shared by a group of experts, a frozen `A`, a rank and scale of its own (#2242)

`ExpertsLoRA` takes `design=`, or reads `E4B_EXPERT_ADAPTER` when it is not given, for example
`E4B_EXPERT_ADAPTER="groups=16,r=32,scale=0.25"`. Unset or empty is the shipped adapter: the same tensors, names, draw,
kernel calls and bytes as before. It is a measurement switch, and no measurement of it is claimed here.

- `groups=G`: `G` equal blocks of consecutive experts, each sharing one `A` and one `B` (`design=` also takes any
  expert-to-group map). Routing, base weights and expert outputs are untouched.
- `freeze_a=1`: the experts' `A` stays as drawn and only `B` trains (the LoRA-FA design).
- `r=`, `scale=`: the expert adapters' rank and multiplier, apart from the attention adapters' (`R` / `ALPHA`). `r=` needs
  `scale=` beside it, because `alpha / r` would not say which rank it means.

A map and a scale are saved with the adapter, and a file is refused under any other. The merged-arena writer refuses a file
that holds either: it used to ignore tensors it does not know.

The reference loop, `enable_fast_train` and `enable_fast` run a shared adapter. `enable_batched_train` and
`enable_hybrid_train` refuse one by name, since they read one adapter per expert; `prepare_qlora_training` refuses any
design, since its adapter manifest records one `r` and `alpha`, and so does the adapter server; `E4B_DOWN_SKIP=1` runs a shared adapter's layers in full.
Attention adapters never read the switch.
