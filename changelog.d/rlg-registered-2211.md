### RLG registered (#2211): with every layer's routing locked to the reference's, does the fused MoE training path match the reference's gradients? (bench and prereg only)

- `bench/rlg/RLG-PREREG.md` registers, before any run, a correctness gate for `enable_fast_train` on Qwen3-30B-A3B: a forward
  hook on each layer's router hands the experts the reference's own routes (Variant A: its indices and weight values, the weights
  a leaf that takes gradients; Variant B, diagnostic: its indices, the weights recomputed from the step's own logits), and the
  router's own choice is logged, never used.
- The fused path passes when its distance to the reference is at most twice the distance of the same load with fp32 expert
  compute, on dL/d(embeddings) and every layer's MoE output, input gradient, weight gradient and four adapter-gradient groups,
  end to end and in each layer's local replay. The loss, one number whose ratio to its envelope does not concentrate, is
  reported beside them and not gated. A failure is FALSIFIED whatever rho is, stated in advance. LoRA B is
  seeded non-zero, so no adapter-A gradient is a comparison of zeros, and a comparison of zeros is VOID.
- No package code changes and no default moves. A run waits for an owner line on #2211.
