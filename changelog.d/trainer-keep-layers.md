### Training: whole decoder layers can be kept instead of recomputed (`E4B_TRAIN_KEEP_LAYERS_GB`, off by default)

Gradient checkpointing runs every decoder layer twice. `E4B_TRAIN_KEEP_LAYERS_GB=24` gives `python -m experts4bit_qlora.train` what `keep_layers_under_gb` gives a loop of your
own: for each micro-batch as many of the last layers are kept as fit under that many GB allocated, and the gradients are the same bytes (but with `E4B_DOWN_SKIP=1`, where the recompute itself rounds one of them another way). PyTorch's cache and CUDA's own memory
come on top, so give a number well below the card's size.

- It needs Qwen3-MoE, `FAST_TRAIN=1`, the experts on the card, both adapters and a frozen router. Anything else is refused, and nearly all of it before the model is loaded.
- It goes together with `E4B_TRAIN_PAD_EXPERTS=0`, and then asks for `NF4_QLORA_PAD_BUCKETS=1` too. Layers are priced with the padding, so fewer may be kept than would fit.
- If the card runs out of memory with it, the trainer recomputes every layer from that step on. The token budget is halved only if that doesn't help.
- `keep_layers_under` now refuses `NF4_QLORA_PAD_BUCKETS=0`, and a `NF4_QLORA_PAD_BUCKETS_MIN_ROWS` above the default. With them a kept layer could hold more than its price.
- **What it saves:** with `E4B_TRAIN_KEEP_LAYERS_GB=28` on one RTX 5090, in the trainer's own loop on alpaca, 10 % of a step at `TOKEN_BUDGET=2048` and 7 % at 4096, and 4 %
  at both with 26. That is beside `E4B_TRAIN_PAD_EXPERTS=0`, `E4B_TRAIN_PAD_MASK=0`, `GNF4_DECODED_FROM_ROWS=on` and `NF4_QLORA_PAD_BUCKETS=1`. The gradients were the same bytes, and
  the peak stayed under the limit: 27.2 GB allocated, 1.8 to 3.3 GB more than without it (`bench/dnm/RESULTS-dnm.md`).

After a step that ran out of memory with `TOKEN_BUDGET=0` the stream now gives that step's rows again.

The trainer also no longer holds a micro-batch's output, with its logits, during the backward. Losses and gradients are the same.
