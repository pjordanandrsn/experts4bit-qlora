### `layer_major_step(..., route_group=g)`: `g` micro-batches share one routing read, every product unchanged (opt-in, default 1; #2286)

- **What it is.** Under `enable_fast_train`, each MoE layer reads its dispatch plan from the GPU once per micro-batch.
  `route_group=g` builds the plans of `g` micro-batches in one read and runs everything else exactly as `moe_group=1` does:
  the same products on the same rows, in the same backward order. With `E4B_ROUTE_PLAN_REUSE=1` the recompute reads nothing
  either. The first use on a model checks that the losses equal the stock step's bytes and refuses if they do not.
- **Why.** `moe_group=g` saves the same reads by merging the micro-batches' products, which changes losses, gradients and later
  routes. A CPU census on one tiny model (`bench/rgp/MECHANISM-CPU.md`) finds that the merged expert dispatch leaves the
  ungrouped run from the second training step, even where no product depends on its batch size, because the adapters' gradient
  is summed in another order. `route_group` stayed byte-identical in every cell.
- **Not claimed.** No speed: it saves host reads, and on the one host measured they were worth nothing (lane RGP, #2333), so the option is being removed. On a GPU,
  byte identity is shown on one card for four deterministic steps. It cannot be combined with `moe_group > 1`.
