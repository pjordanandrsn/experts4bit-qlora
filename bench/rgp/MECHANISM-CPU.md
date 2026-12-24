# Which part of grouping micro-batches changes the numbers? A CPU finding (#2286)

`layer_major_step(..., moe_group=g)` runs each layer's MoE block once for `g` micro-batches. It is faster, and its losses,
gradients and later routes are not the ungrouped step's. This note says which part of the grouping does that, and which part
of the speed can be had without it. **It is a mechanism check on a tiny model on a CPU. It measures no card and no speed.**

## The finding

1. **In this model, merging the experts' products changes the training run even where every kernel gives a row the same bits at
   every batch size.** The adapters' gradient becomes one sum over the group's rows instead of `g` partial sums added in turn,
   and those round differently. The first step's routes and losses agree and every `lora_B` gradient differs (`lora_A`'s are zero
   until `lora_B` moves; `step0_grads_differ` in the JSON). From the second step the adapters differ and routes follow. Any such
   grouping merges that sum, but how far it moves a run was read here only.
2. **Routing each micro-batch on its own (arm C), or an fp32 router (arm E), removes the router's share only.** Neither made the
   merged dispatch exact.
3. **Sharing only the routing read (arm D) changes nothing.** Every loss, gradient, adapter and matrix product was the same
   bytes as the ungrouped run's in every cell, with 15 host reads a step in place of 24 on this three-layer model.

Arm D is `layer_major_step(..., route_group=g)`. It was removed after its reading on a card showed no gain
([`RESULTS-rgp.md`](RESULTS-rgp.md)); the code is at commit `fbac22e5949362c03eddb688698def4e2d271b32`.

## The arms, and what each isolates

| arm | the step | against A, it isolates |
|---|---|---|
| A | `moe_group=1`: every micro-batch's own products | the reference (run twice: it reproduces itself) |
| B | `moe_group=4`: router, frozen experts and adapters on the group's rows | everything grouping changes |
| C | the router per micro-batch, the expert module once on the group's rows (bench only) | the experts' share; **B against C is the router's input shape** |
| D | `route_group=4`: A's products in A's order, the dispatch plans built in one host read | the read alone; **C against D is the experts' product shapes and the adapters' gradient sum** |
| E | A, B, C and D again, each under `enable_fp32_router` | what is left when the router's product is fp32 |

## Counts

Routing decisions (one per token per layer) whose expert set differs from A's, summed over 4 training steps of 1,248 decisions
each. Where a shape rule is emulated, the range is over 3 rules. "Step 0" is the first step, where the adapters are still zero.

| products whose bits depend on the batch's shape | router | B | C | D |
|---|---|---|---|---|
| none (this CPU as it is) | bf16 | 42 (step 0: 0) | 42 (step 0: 0) | **0** |
| none | fp32 | 35 (step 0: 0) | 35 (step 0: 0) | **0** |
| all | bf16 | 118 to 179 (step 0: 20 to 28) | 55 to 62 (step 0: 1 to 4) | **0** |
| all | fp32 | 49 to 54 (step 0: 0 to 1) | 49 to 53 (step 0: 0 to 1) | **0** |
| the router's | bf16 | 122 to 175 (step 0: 21 to 29) | 47 to 56 (step 0: 0) | not run |
| the adapters' | bf16 | 43 to 49 (step 0: 0) | 43 to 49 (step 0: 0) | not run |
| the frozen experts' | bf16 | 40 to 61 (step 0: 1 to 4) | 40 to 61 (step 0: 1 to 4) | not run |
| all, with fp32 partial sums | bf16 | 41 to 52 (step 0: 1 to 4) | 41 to 52 (step 0: 1 to 4) | not run |

The first row is the point: with no shape dependence anywhere, B and C still leave A's run at the second step.

## What is real here and what is emulated

- **Real:** the package's `layer_major_step`, `enable_fast_train`'s fused training forward, NF4 experts under `ExpertsLoRA` in
  bf16, the re-entrant checkpoint, grouped-nf4-gemm 0.51.0's own adapter product, AdamW.
- **A stand-in:** the frozen grouped product (it needs CUDA), here a bitsandbytes decode and one fp32 product per expert.
- **Emulated:** shape dependence. On this CPU a bf16 row's product does not depend on how many rows share the call. The script
  cuts a product's sum into parts chosen by its shape and a seed, so the same shape always gives the same bits. That says which
  products *can* move a route. **No count above is a card's rate**, and the ranking of the rows is not evidence about a card.

## What earlier lanes already settled, and what is open

Settled on a card, all at the first step, where the adapters are zero and so silent: grouping flips routes under the bf16 router
on Qwen3-30B-A3B, OLMoE-1B-7B and Mixtral-8x7B; the fp32 router removes all of them on OLMoE, almost none on Mixtral
([XFF](../xff/RESULTS-xff.md)) and most on Qwen3-30B-A3B ([XFR](../xfr/RESULTS-xfr.md)). `moe_group`'s speed and held-out loss
are read in [XMB](../xmb/RESULTS-xmb.md), [XMF](../xmf/RESULTS-xmf.md) (since void for citation), [XN3](../xn3/RESULTS-xn3.md) and [XNF](../xnf/RESULTS-xnf.md). None of that is
repeated here. Those lanes license no attribution to a channel.

Open when this was written, and since read on one card by lane RGP ([`RESULTS-rgp.md`](RESULTS-rgp.md)): whether `route_group` is byte-identical there (its tests bind the operations, not a GPU's
kernels), how much of `moe_group`'s speed it keeps, and the size of each channel after the first step.

Scope of the counts: one tiny model, one set of batches, three emulated shape rules. They show that a route can move, not how
often one does.

## Reproduce

At that commit, not on a later `main`:

```bash
python bench/rgp/mechanism_cpu.py --steps 4 --seeds 3 --out mechanism_cpu.json
```

`mechanism_cpu.json` beside this file is that run (torch 2.16.0 CPU, transformers 5.27.1, Linux aarch64; about 4 minutes on
two idle cores).
