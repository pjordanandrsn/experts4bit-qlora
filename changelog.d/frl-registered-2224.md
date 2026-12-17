### FRL registered (#2224): do fp32 router logits remove rounding-driven route flips, and shrink Mixtral's loss divergence across gather order and cards? (bench and prereg only)

- `bench/frl/FRL-PREREG.md` registers, before any kit or run, a lane that computes every MoE router's logits in fp32. A
  frozen fp32 copy of each router runs the family's own code, and the routing weights handed to the experts keep the stock
  dtype.
- Part (a) uses lane RFM's measurement on Qwen3-30B-A3B (two cards), OLMoE, Qwen3.6 and Mixtral. It asks whether at least
  half of the local route flips go away, read with a 95% interval.
- Part (b) uses lane HTG's step stage on Mixtral-8x7B (an L40S and an H100 NVL), three seeds per router. It asks whether the
  two gather orders then agree within HTG's 0.01 bar and the two cards within 0.05, each gap shrinking to at most a third.
- It also bounds the switch's step time and memory. No package code changes and no default moves. A run waits for an owner
  line on #2224.
