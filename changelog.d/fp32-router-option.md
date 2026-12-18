### The MoE router in fp32 as a package option (`experts4bit_qlora.engines.fp32_router`, #2296)

- **`enable_fp32_router(model)`** rebinds every decoder layer's router (`layer.mlp.gate`) to a frozen fp32 copy of itself:
  the hidden state is upcast, the copy (the family's own router code, its weight the bf16 weight upcast exactly) computes
  the logits, routing weights and indices, and the routing weights go back to the dtype the stock router returns. The
  copy is held outside the module tree, so parameters, `state_dict` and adapters are unchanged.
  **`disable_fp32_router(model)`** restores the stock forward; **`fp32_router_calls(model)`** counts calls per layer.
- **Off unless called.** Nothing in the package enables it; every default path is unchanged.
- **Why:** with `layer_major_step(..., moe_group=g > 1)` grouping changes the bf16 router's near-tie decisions. On
  OLMoE-1B-7B the fp32 router removed every route flip grouping caused (lane XFF) and grouped training passed the
  held-out check (lane XOF) where the stock router failed it (lane XMF). On Qwen3-30B-A3B the fp32 router has a held-out
  cost of its own (lane XNF). Lane FRP (#2297) measures the option itself on OLMoE.
- It is lane FRL's bench switch (`bench/frl/frl_router.py`) as a package function, without the switch's per-call evidence.
  Unlike the switch, importing the `kernels` package alone is not refused; a router whose class forward was replaced
  (a hub kernel) is.
