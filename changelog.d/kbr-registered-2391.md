### KBR registered (#2391): a step under 1,925 ms on what a user gets

`bench/kbr/KBR-PREREG.md`: Qwen3-30B-A3B on one RTX 5090 with a slow processor, `keep_layers_under_gb=24.0` against the default, no variable set, D F F D. The bars: every step median of the setting under 1,925 ms, every allocated peak under 24 GB, the same gradients, the same held-out loss.
