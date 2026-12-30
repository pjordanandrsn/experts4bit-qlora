### Training: the padding can be left out of the attention's mask and out of the experts (both off by default)

The trainer pads the rows of a micro-batch on the right to one width. On its own data about half of all positions are padding. No token ever sees
them, and they have no loss.

- `E4B_TRAIN_PAD_MASK=0` leaves the padding mask out of the training forward, so PyTorch may take its causal attention kernel. On one RTX 5090 it
  saved 8 % of a long micro-batch, with gradients as near fp32 as today's, and the trainer's two loops ran with it and
  `GNF4_DECODED_FROM_ROWS=on` together (`bench/dnm/RESULTS-dnm.md`).
- `E4B_TRAIN_PAD_EXPERTS=0` calls the experts with the tokens alone. The tokens' losses and gradients stay the same up to rounding, and a checkpointed
  layer's recompute has its own micro-batch's places, in the layer-major step too. In the trainer's own loop on alpaca, on one RTX 5090, it
  saved 38 % of a step, and 46 % together with the two switches above, with the experts' gradients as near fp32 as today's. It held 1.3 GB more. Six whole
  trainings with all three switches took 54 % less time than six with today's settings, 139 s in place of 302, and ended at the same loss
  (`bench/dnm/RESULTS-dnm.md`). That was with `TOKEN_BUDGET=4096`. At the default of 2048, with `NF4_QLORA_PAD_BUCKETS=1` beside them, five whole trainings took 191 s in place of
  233, 18 % less, with the same loss and the same memory. `GNF4_DECODED_FROM_ROWS=on` hardly acts there.
  With fewer rows a call can fall below the size from which `GNF4_DECODED_FROM_ROWS=on` decodes an expert once. `TRAIN_ARENA` is refused with it. A resumed run
  that sets it differently says so in its log and goes on.
- `layer_major_step` takes `real_places` in a micro-batch, for models whose experts leave the padding out (`engines/pad_experts.py`).
