### The fused rotary embedding runs again on new installs

With transformers 5.25.0 or later, training left the rotary embedding on the model's own path without saying so. Results were right; steps were a little slower than they should be. From that version on transformers requires the `kernels` package, which wraps `apply_rotary_pos_emb` and hides its argument names, and e4b looked for those names. The check that was already there, comparing the function's output byte for byte, now decides alone.

- A model whose rotary embedding computes something else (ERNIE-4.5, gpt-oss) keeps its own, now with a warning.
- `prepare_qlora_training`'s report gives the number of modeling files and norms that run fused (`fused_rope`, `fused_rmsnorm`). Until now `true` there meant only that it was asked for, also for a model that keeps its own.
- The warning that a hybrid model's recurrent blocks run transformers' slow reference path was lost the same way and is back.
- `bench/gpu-contract` can install a chosen transformers version (`GC_TRANSFORMERS`), so a release check can use what a new install gets.
