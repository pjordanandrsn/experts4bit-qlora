### Omit expert adapters during attention-only NF4 training

The trainer and recipe can skip the expert parameter banks at construction. The frozen projections still pass input gradients. Loads that need a trained expert delta keep the ordinary wrapper and the default loader behavior.
