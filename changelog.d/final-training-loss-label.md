### Corrections in the claims register: the loss that five parity rows compare, and one row's commit

The four `e4b-internal-parity` claims (Qwen3, Granite, OLMoE, Qwen3.5) and `e4b.parity.gemma4.train-internal` named the wrong loss. Values, bands and
verdicts stand. Gemma 4's held-out difference in the same run was 0.15985 nats, larger than the 0.08257 the row gives for training. For the other four it
was 0.0005, 0.0002, 0.00116 and 0.00007, each smaller than the row's value.

`e4b.train.h2h.unsloth.qwen3.h100.release-0.45.0` named another run's commit in its conditions. The run used `3888fca`, as its versions file and the row's
hardware field say. Its value (1.061) and verdict stand.
